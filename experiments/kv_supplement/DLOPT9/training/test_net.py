"""Offline CPU checks for net.py. Run with python test_net.py."""
from copy import deepcopy
from unittest.mock import patch

import torch

import net
from net import LM, VARIANTS


def small(variant):
    return LM(variant, dim=24, heads=3, ffn=40, vocab=53).double()


def close(a, b):
    torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-8)


def dense(q, k, v, local, cutoff):
    """Independent, quadratic reference for all attention paths."""
    end = k.shape[-2]
    i = torch.arange(end - q.shape[-2], end)[:, None]
    j = torch.arange(end)[None, :]
    reject = j > i
    if local:
        reject |= i - j >= 64
    reject |= (i >= end - 32) & (j < cutoff)
    scores = (q @ k.transpose(-2, -1)) / q.size(-1)**0.5
    return scores.masked_fill(reject, -torch.inf).softmax(-1) @ v


def test_attention():
    # Full blocks, tail padding, short and long past, and one-token decoding.
    for length, past in ((1, 80), (32, 127), (64, 0), (65, 0), (128, 0),
                         (159, 0), (129, 10), (77, 120), (512, 0)):
        end = length + past
        args = [torch.randn(2, n, 2, 8, dtype=torch.double, requires_grad=True).transpose(1, 2)
                for n in (length, end, end)]
        for cutoff in (0, max(0, end - 63)):
            actual = net._attention(*args, True, cutoff)
            expected = dense(*args, True, cutoff)
            close(actual, expected)
            grad = torch.randn_like(actual)
            for a, b in zip(torch.autograd.grad(actual, args, grad),
                            torch.autograd.grad(expected, args, grad)):
                close(a, b)


@torch.no_grad()
def check_inference(variant):
    model = small(variant).eval()
    ids = torch.randint(0, 53, (2, 159))
    capture = []
    logits = model(ids, capture=capture)
    depth = 4 if variant == "std4" else 8
    groups = 8 if variant in ("loop", "loop_norm", "std8") else 4
    assert len(capture) == model.depth == depth
    assert model.kv_groups == groups
    assert (model.backbone.second_norms is None) == (variant in ("std8", "std4", "loop", "yoco_tied"))
    assert len({id(x[2]) for x in capture}) == groups
    for i, (h, q, k, v) in enumerate(capture):
        assert h.shape == (2, 159, 24)
        assert q.shape == k.shape == v.shape == (2, 3, 159, 8)
        if i >= groups:
            src = i - 4 if variant == "replay" else 3
            assert k is capture[src][2] and v is capture[src][3]
    changed = ids.clone()
    changed[:, 91:] = (changed[:, 91:] + 1) % 53
    close(model(changed)[:, :91], logits[:, :91])
    cache = {}
    chunks = [model(part, cache=cache) for part in ids.split([12, 72, 1, 73, 1], dim=1)]
    close(torch.cat(chunks, 1), logits)
    assert len(cache) == groups
    for i in range(groups):
        close(cache[i][0], capture[i][2])
        close(cache[i][1], capture[i][3])
    blocks = {1: 96, depth: 96}
    masked = model(ids, blocks=blocks)
    close(masked[:, :-32], logits[:, :-32])
    assert (masked[:, -32:] - logits[:, -32:]).abs().max() > 1e-8
    expected_local = {"local_last": {5, 6, 7}, "local_first": {6, 7, 8},
                      "local_all": {5, 6, 7, 8}}.get(variant, set())
    calls = []

    def reference(q, k, v, local, cutoff):
        calls.append((local, cutoff))
        return dense(q, k, v, local, cutoff)

    with patch.object(net, "_attention", reference):
        close(masked, model(ids, blocks=blocks))
    assert calls == [(i in expected_local, blocks.get(i, 0)) for i in range(1, depth + 1)]


def check_gradients(variant):
    model = small(variant)
    ids = torch.randint(0, 53, (1, 77))
    out = model(ids)
    out.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    if variant in ("std4", "std8"):
        return
    layers = model.backbone.layers
    baseline = {name: p.grad.clone() for name, p in layers.named_parameters()}
    model.zero_grad(set_to_none=True)
    split = deepcopy(layers)
    split_out = model(ids, split=split)
    close(split_out, out)
    split_out.square().mean().backward()
    second = dict(split.named_parameters())
    for name, p in layers.named_parameters():
        g2 = second[name].grad
        skipped = (model.kv_groups == 4 and name.endswith(("wk.weight", "wv.weight")))
        skipped |= (model.backbone.second_norms is not None and "norm" in name)
        assert (g2 is None) == skipped, (variant, name)
        close(baseline[name], p.grad if g2 is None else p.grad + g2)


def test_models():
    for variant in VARIANTS:
        check_inference(variant)
        check_gradients(variant)
        print(variant, "OK")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(9)
    test_attention()
    test_models()
    print("All CPU model checks passed.")
