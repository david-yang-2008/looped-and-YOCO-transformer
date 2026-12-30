"""DLOPT 9. Original parameter names and initialization, PyTorch SDPA, no dropout."""
import torch
from torch import nn
from torch.nn import functional as F


VARIANTS = ("std8", "std4", "loop", "loop_norm", "yoco_tied", "yoco",
            "replay", "local_last", "local_first", "local_all")
WINDOW = 64
# 1-based calls using a rolling window on the first pass's D keys and values.
LOCAL = {"local_last": (5, 6, 7), "local_first": (6, 7, 8), "local_all": (5, 6, 7, 8)}


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        z = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        z = z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + 1e-6)
        return z.to(x.dtype) * self.weight


def rope(x, angles):
    cos, sin = (a.to(x.dtype) for a in angles)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


def _allowed(i, j, end, cutoff, local):
    # SDPA boolean masks use True for an allowed edge.
    keep = (j <= i) & (j >= 0)
    if local:
        keep = keep & (j > i - WINDOW)
    if cutoff:
        keep = keep & ((i < end - 32) | (j >= cutoff))
    return keep


def _attention(q, k, v, local, cutoff):
    """Positions of q form the suffix of the absolute positions of k."""
    b, heads, length, d = q.shape
    end = k.size(-2)
    offset = end - length
    sdpa = F.scaled_dot_product_attention
    if not local and not cutoff and offset == 0:
        return sdpa(q, k, v, is_causal=True)
    if length == 1 and not cutoff:
        # A one-token query sees the entire prefix or its last WINDOW tokens.
        start = max(0, end - WINDOW) if local else 0
        return sdpa(q, k[:, :, start:], v[:, :, start:])
    if not local or length <= WINDOW:
        start = max(0, offset - WINDOW + 1) if local else 0
        i = torch.arange(offset, end, device=q.device)[:, None]
        j = torch.arange(start, end, device=q.device)[None, :]
        return sdpa(q, k[:, :, start:], v[:, :, start:],
                    attn_mask=_allowed(i, j, end, cutoff, local))

    # Each query block sees only the preceding and current KV blocks. Fold
    # (batch,head) into the batch axis and use the SDPA head axis for blocks.
    # Shape of the mask is [ceil(T/W), W, 2W], never [T,T] for this path.
    w = WINDOW
    pad = (-length) % w
    n = (length + pad) // w
    queries = F.pad(q, (0, 0, 0, pad)).reshape(b * heads, n, w, d)

    def tiles(x):
        x = x[:, :, max(0, offset - w):]
        x = F.pad(x, (0, 0, max(0, w - offset), pad))
        return x.flatten(0, 1).unfold(1, 2 * w, w).transpose(-1, -2)

    base = offset + torch.arange(n, device=q.device)[:, None, None] * w
    i = base + torch.arange(w, device=q.device)[None, :, None]
    j = base + torch.arange(-w, w, device=q.device)[None, None, :]
    mask = _allowed(i, j, end, cutoff, True)
    out = sdpa(queries, tiles(k), tiles(v), attn_mask=mask[None])
    return out.reshape(b, heads, n * w, d)[:, :, :length]


class TransformerLayer(nn.Module):
    def __init__(self, dim, heads, ffn):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.norm1 = RMSNorm(dim)
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.gate = nn.Linear(dim, ffn, bias=False)
        self.up = nn.Linear(dim, ffn, bias=False)
        self.down = nn.Linear(ffn, dim, bias=False)

    def split_heads(self, x):
        return x.reshape(x.shape[0], x.shape[1], self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x, angles, *, past, shared, norms, local, cutoff, outproj=None):
        norm1, norm2 = (self.norm1, self.norm2) if norms is None else norms
        z = norm1(x)
        q = rope(self.split_heads(self.wq(z)), angles)
        if shared is None:
            k = rope(self.split_heads(self.wk(z)), angles)
            v = self.split_heads(self.wv(z))
            if past is not None:
                k = torch.cat((past[0], k), dim=2)
                v = torch.cat((past[1], v), dim=2)
        else:
            k, v = shared  # already rotated; gradients flow into the writer
        attn = _attention(q, k, v, local, cutoff).transpose(1, 2).reshape_as(x)
        u = x + (self.wo if outproj is None else outproj)(attn)
        y = norm2(u)
        h = u + self.down(F.silu(self.gate(y)) * self.up(y))
        return h, q, k, v


class TransformerBackbone(nn.Module):
    def __init__(self, variant, dim, heads, ffn):
        super().__init__()
        self.variant, self.dim, self.heads = variant, dim, heads
        self.depth = 4 if variant == "std4" else 8
        self.kv_groups = 8 if variant in ("std8", "loop", "loop_norm") else 4
        count = 8 if variant == "std8" else 4
        self.layers = nn.ModuleList(TransformerLayer(dim, heads, ffn) for _ in range(count))
        self.second_norms = None
        if variant not in ("std8", "std4", "loop", "yoco_tied"):
            self.second_norms = nn.ModuleList(
                nn.ModuleList([RMSNorm(dim), RMSNorm(dim)]) for _ in range(4)
            )

    def forward(self, h, cache=None, blocks=None, capture=None, split=None):
        if split is not None and (self.variant in ("std8", "std4") or len(split) != 4):
            raise ValueError("split requires four copied layers of a looped model")
        if cache is not None and not isinstance(cache, dict):
            raise TypeError("Pass an empty dict to start a new cache")
        if blocks:
            if cache is not None:
                raise ValueError("Use full sequences for attention interventions")
            for step, cutoff in blocks.items():
                if not 1 <= step <= self.depth or not 0 <= cutoff <= max(0, h.size(1) - 32):
                    raise ValueError("Invalid call index or intervention removing all allowed keys")
        offset = 0
        if cache:
            if set(cache) != set(range(self.kv_groups)):
                raise ValueError("KV cache does not match model")
            offset = cache[0][0].size(2)
            shape = (h.size(0), self.heads, offset, self.dim // self.heads)
            if any(k.shape != shape or v.shape != shape for k, v in cache.values()):
                raise ValueError("Inconsistent KV shape")
        pos = torch.arange(offset, offset + h.size(1), device=h.device)
        d = self.dim // self.heads
        dtype = torch.float64 if h.dtype == torch.float64 else torch.float32
        even = torch.arange(0, d, 2, device=h.device, dtype=dtype)
        angle = pos[:, None] * (10000.0 ** (-even / d))
        angles = angle.cos(), angle.sin()
        written = []
        local_steps = LOCAL.get(self.variant, ())
        for i in range(self.depth):
            repeated = i >= 4 and self.variant != "std8"
            layers = split if repeated and split is not None else self.layers
            layer = layers[i - 4 if repeated else i]
            norms = self.second_norms[i - 4] if repeated and self.second_norms is not None else None
            shared = None
            if i >= self.kv_groups:
                shared = written[i - 4 if self.variant == "replay" else 3]
            h, q, k, v = layer(
                h, angles, past=cache.get(i) if cache else None, shared=shared, norms=norms,
                local=i + 1 in local_steps, cutoff=blocks.get(i + 1, 0) if blocks else 0,
            )
            if capture is not None:
                capture.append((h, q, k, v))
            if shared is None:
                written.append((k, v))
        if cache is not None:
            cache.update(enumerate(written))
        return h


class LM(nn.Module):
    """cache={} starts incremental decoding; blocks={call: cutoff} modifies the last 32 queries.

    capture=[] records each (h, rotated_q, rotated_k, v) without detaching.
    split=deepcopy(model.backbone.layers) separates second-pass weight gradients.
    """
    def __init__(self, variant, dim=512, heads=8, ffn=2048, vocab=32000):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant}")
        if min(dim, heads, ffn, vocab) < 1 or dim % (2 * heads):
            raise ValueError("Use positive dimensions and an even width per head")
        self.variant, self.dim, self.heads = variant, dim, heads
        self.ffn_dim, self.vocab = ffn, vocab
        self.embed = nn.Embedding(vocab, dim)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.backbone = TransformerBackbone(variant, dim, heads, ffn)
        self.depth, self.kv_groups = self.backbone.depth, self.backbone.kv_groups
        self.norm = RMSNorm(dim)

    def forward(self, ids, cache=None, blocks=None, capture=None, split=None):
        if ids.ndim != 2 or not ids.size(1):
            raise ValueError("ids should have shape [batch, length] with positive length")
        h = self.backbone(self.embed(ids), cache=cache, blocks=blocks, capture=capture, split=split)
        return F.linear(self.norm(h), self.embed.weight)
