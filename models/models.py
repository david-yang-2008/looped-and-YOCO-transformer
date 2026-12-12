"""用户 Q9-50M 的输入与输出，中间接三张图对应的 TransformerBackbone。"""

import torch
from torch import nn
from torch.nn import functional as F

from backbones import RMSNorm, TransformerBackbone

VOCAB = 32000
WIDTH = 512
HEADS = 8


class LanguageModel(nn.Module):
    mode: str  # 由三个具名入口分别指定

    def __init__(self, ffn_dim=2048):
        super().__init__()
        if ffn_dim not in (1536, 2048):
            raise ValueError("FFN 维度请选择 2048（新包）或 1536（原图）")
        self.ffn_dim = ffn_dim
        self.embed = nn.Embedding(VOCAB, WIDTH)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.backbone = TransformerBackbone(self.mode, dim=WIDTH, heads=HEADS, ffn_dim=ffn_dim)
        self.norm = RMSNorm(WIDTH)

    def forward(self, ids, cache=None):
        """输入无填充的 [B,T] 整数编号，返回 [B,T,32000] 的未归一化分数。

        训练时 cache=None。增量推理时，从空字典开始，每次只输入新增 token。
        """
        if ids.ndim != 2 or ids.shape[1] == 0:
            raise ValueError("ids 应为非空序列组成的二维张量 [B,T]")
        h0 = self.embed(ids)
        if cache is None:
            h8 = self.backbone(h0)
        else:
            if not isinstance(cache, dict) or set(cache) != set(range(len(cache))):
                raise ValueError("cache 必须是从 0 连续编号的字典，首次请传空字典")
            past = tuple(cache[i] for i in range(len(cache))) if cache else None
            h8, updated = self.backbone(h0, past_kv=past, use_cache=True)
            cache.update(enumerate(updated))
        # 同一矩阵既查词嵌入，又作输出投影。不要另外初始化 LM Head。
        return F.linear(self.norm(h8), self.embed.weight)


def build_model(mode, ffn_dim=2048):
    """供自检与载入 checkpoint 使用。直接训练请运行对应入口。"""
    from standard_transformer import StandardTransformer
    from looped_transformer import LoopedTransformer
    from looped_yoco import LoopedYOCO
    classes = {cls.mode: cls for cls in (StandardTransformer, LoopedTransformer, LoopedYOCO)}
    if mode not in classes:
        raise ValueError(f"未知模型 {mode}")
    return classes[mode](ffn_dim=ffn_dim)
