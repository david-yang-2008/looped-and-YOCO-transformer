"""按三张图实现的 Transformer 主干。输入 h0，输出 h8，形状均为 [B, T, 512]。

不包含词表、Embedding、最后的 RMSNorm、LM Head 或损失函数。
每条样本是一段连续有效的 token，使用因果掩码，不含 padding。
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


# 每对缓存的 K、V 都是 [批量, 头数, 已有长度, 每头维度]，其中 K 已经旋转。
KV = tuple[Tensor, Tensor]
Cache = tuple[KV, ...]


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        z = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        z = z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + 1e-6)
        return z.to(x.dtype) * self.weight


def rope(x: Tensor, positions: Tensor) -> Tensor:
    """对每个头的相邻两个分量作旋转。增量解码时 positions 从已有长度开始。"""
    width = x.size(-1)
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    even = torch.arange(0, width, 2, device=x.device, dtype=dtype)
    angle = positions[:, None] * (10000.0 ** (-even / width))
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class TransformerLayer(nn.Module):
    """单层展开。两处 Pre-RMSNorm、因果多头注意力、SwiGLU、两次残差。"""

    def __init__(self, dim: int, heads: int, ffn_dim: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = RMSNorm(dim)
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.gate = nn.Linear(dim, ffn_dim, bias=False)
        self.up = nn.Linear(dim, ffn_dim, bias=False)
        self.down = nn.Linear(ffn_dim, dim, bias=False)

    def split_heads(self, x: Tensor) -> Tensor:
        batch, length, _ = x.shape
        return x.reshape(batch, length, self.heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        x: Tensor,
        positions: Tensor,
        future: Tensor,
        *,
        past: KV | None = None,
        shared: KV | None = None,
        norms: nn.ModuleList | None = None,
    ) -> tuple[Tensor, KV]:
        norm1, norm2 = (self.norm1, self.norm2) if norms is None else norms
        z = norm1(x)
        q = rope(self.split_heads(self.wq(z)), positions)

        if shared is None:
            k = rope(self.split_heads(self.wk(z)), positions)
            v = self.split_heads(self.wv(z))
            if past is not None:
                # 当前层历史位置的 KV 与本次新位置的 KV 沿序列轴拼接。
                k = torch.cat((past[0], k), dim=2)
                v = torch.cat((past[1], v), dim=2)
        else:
            # 图 3 第二轮直接读取首轮 D 的完整 KV，不重复旋转 K，不截断梯度。
            k, v = shared

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        weights = torch.softmax(scores.masked_fill(future, float("-inf")), dim=-1)
        attention = (weights @ v).transpose(1, 2).reshape_as(x)
        u = x + self.wo(attention)

        y = norm2(u)
        h = u + self.down(F.silu(self.gate(y)) * self.up(y))
        return h, (k, v)


class TransformerBackbone(nn.Module):
    """standard 为 ABCDEFGH，loop 和 yoco 均为 ABCDABCD。

    默认 FFN 按 Q9-50M 取 2048，原图可传 ffn_dim=1536。
    """

    def __init__(
        self, mode: str, *, dim: int = 512, heads: int = 8, ffn_dim: int = 2048
    ):
        super().__init__()
        if mode not in ("standard", "loop", "yoco"):
            raise ValueError("mode 只能为 standard、loop 或 yoco")
        if min(dim, heads, ffn_dim) <= 0 or dim % (2 * heads):
            raise ValueError("维度必须为正，并且每个头的维度必须为偶数")
        self.mode = mode
        self.dim = dim
        self.heads = heads
        count = 8 if mode == "standard" else 4
        self.layers = nn.ModuleList(
            [TransformerLayer(dim, heads, ffn_dim) for _ in range(count)]
        )
        self.second_norms = None
        if mode == "yoco":
            # 图 3 的 γ(1)、γ(2) 分开。每层的注意力和 MLP 也各有一个增益。
            self.second_norms = nn.ModuleList(
                [nn.ModuleList([RMSNorm(dim), RMSNorm(dim)]) for _ in range(4)]
            )

    def _past_length(self, cache: Cache | None, x: Tensor) -> int:
        if cache is None:
            return 0
        count = 4 if self.mode == "yoco" else 8
        if len(cache) != count:
            raise ValueError(f"{self.mode} 需要 {count} 组历史 KV")
        length = cache[0][0].size(2)
        expected = (x.size(0), self.heads, length, self.dim // self.heads)
        for k, v in cache:
            if k.shape != expected or v.shape != expected:
                raise ValueError(f"历史 K、V 的形状都应为 {expected}")
            if k.device != x.device or v.device != x.device:
                raise ValueError("历史 KV 与输入必须在同一设备")
        return length

    def forward(
        self, h0: Tensor, *, past_kv: Cache | None = None, use_cache: bool = False
    ) -> Tensor | tuple[Tensor, Cache]:
        """训练时调用 model(h0)。增量推理时传入新增位置和同一模型上次返回的 KV。"""
        if h0.ndim != 3 or h0.size(-1) != self.dim or h0.size(1) == 0:
            raise ValueError(f"输入 h0 应为 [B, T, {self.dim}]，且 T > 0")
        if not h0.is_floating_point():
            raise TypeError("输入应为浮点隐藏状态，请在主干外完成词嵌入")

        offset = self._past_length(past_kv, h0)
        end = offset + h0.size(1)
        positions = torch.arange(offset, end, device=h0.device)
        # [新查询数, 全部键数]。只屏蔽绝对位置晚于当前查询的键。
        future = torch.arange(end, device=h0.device)[None, :] > positions[:, None]

        # 左侧接口。h0 由外部 Embedding 提供。
        h = h0
        cache = []
        for i in range(4):  # 图 1、2、3 的前四次调用都是 A → B → C → D。
            past = None if past_kv is None else past_kv[i]
            h, kv = self.layers[i](h, positions, future, past=past)
            if use_cache:
                cache.append(kv)

        # 此时 h 是 h4。kv 正是首轮 D 的注意力投影得到的 (RoPE(K), V)。
        if self.mode == "yoco":
            kv_d = kv
            for i in range(4):
                h, _ = self.layers[i](
                    h, positions, future, shared=kv_d, norms=self.second_norms[i]
                )
        else:
            for i in range(4):
                # 图 1 用 E、F、G、H，图 2 再用 A、B、C、D（含两处归一化）。
                layer = self.layers[i + 4] if self.mode == "standard" else self.layers[i]
                # 即使共用参数，后四次调用的历史 KV 也与前四次分开。
                past = None if past_kv is None else past_kv[i + 4]
                h, kv = layer(h, positions, future, past=past)
                if use_cache:
                    cache.append(kv)

        # 右侧接口。h 是图中的 h8，末层 RMSNorm 和 LM Head 留给外部。
        return (h, tuple(cache)) if use_cache else h


if __name__ == "__main__":
    for name in ("standard", "loop", "yoco"):
        net = TransformerBackbone(name)
        params = sum(p.numel() for p in net.parameters())
        print(f"{name:8s}   独立层 {len(net.layers)}   执行 8 次   主干参数 {params:,}")
        del net
