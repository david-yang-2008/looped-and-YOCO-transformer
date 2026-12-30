"""Small CPU checks. Run python -m unittest -v test_model from this directory."""
import math
import unittest

import torch
from torch.nn import functional as F

import replay
from model import ARMS, Model, kv_bytes, slots


# Keep the specification independent of the implementation's Design objects.
# Each row gives the local layers, private second-pass WO and KV writers.
SPEC = {
    "R": ("", "", "ABCD"),
    "W": ("AB", "", "ABCD"),
    "S": ("", "AB", "ABCD"),
    "WS": ("AB", "AB", "ABCD"),
    "C": ("CD", "", "ABCD"),
    "D": ("AB", "CD", "ABCD"),
    "F": ("AB", "AB", "ABCDAB"),
}
SMALL = dict(dim=32, heads=4, ffn=64, vocab=128)


def make_model(arm, heads=4):
    torch.manual_seed(41)
    return Model(arm, **{**SMALL, "heads": heads}).double()


def close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-8)


def dense(model, ids, *, tied=False):
    """Full-sequence reference without SDPA, tiling, KV cache or replay.rope."""
    local, split, writers = SPEC[model.arm]
    x = model.embed(ids)
    d = model.dim // model.heads
    pos = torch.arange(ids.shape[1])
    lag = pos[:, None] - pos[None, :]
    angle = pos[:, None] * (10000.0 ** (-torch.arange(0, d, 2).double() / d))
    rotation = torch.polar(torch.ones_like(angle), angle)

    def rotate(t):
        z = torch.view_as_complex(t.unflatten(-1, (d // 2, 2)))
        return torch.view_as_real(z * rotation).flatten(-2)

    states = []
    for step, name in enumerate("ABCDABCD"):
        i = step % 4
        layer = model.backbone.layers[i]
        n1, n2 = (layer.norm1, layer.norm2) if step < 4 else model.backbone.second_norms[i]
        z = n1(x)
        q = rotate(layer.split_heads(layer.wq(z)))
        if step < len(writers):
            k = rotate(layer.split_heads(layer.wk(z)))
            v = layer.split_heads(layer.wv(z))
        else:
            k, v = states[i][2:]
        score = q @ k.transpose(-1, -2) / math.sqrt(d)
        blocked = lag < 0
        if name in local:
            blocked = blocked | (lag >= 64)
        weights = score.masked_fill(blocked, -torch.inf).softmax(dim=-1)
        proj = model.private[name] if step >= 4 and name in split and not tied else layer.wo
        u = x + proj((weights @ v).transpose(1, 2).reshape_as(x))
        z = n2(u)
        x = u + layer.down(F.silu(layer.gate(z)) * layer.up(z))
        states.append((x, q, k, v))
    return F.linear(model.norm(x), model.embed.weight), states


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        cls.addClassCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        cls.ids = torch.randint(128, (2, 209), generator=torch.Generator().manual_seed(17))

    def test_replay_baseline(self):
        self.assertEqual(set(ARMS), set(SPEC))
        model = make_model("R")
        torch.manual_seed(41)
        base = replay.LM("replay", **SMALL).double()
        close(model.state_dict(), base.state_dict())
        expected = base(self.ids[:, :-1])
        actual = model(self.ids[:, :-1])
        close(actual, expected)
        for logits in (expected, actual):
            F.cross_entropy(logits.flatten(0, 1), self.ids[:, 1:].flatten()).backward()
        close({n: p.grad for n, p in model.named_parameters()},
              {n: p.grad for n, p in base.named_parameters()})

    @torch.inference_mode()
    def test_dense_attention_and_replay(self):
        for arm, (_, _, writers) in SPEC.items():
            with self.subTest(arm=arm):
                model = make_model(arm)
                # Distinguish initially identical WO copies and normalization pairs.
                for proj in model.private.values():
                    proj.weight.normal_(std=0.12)
                for norm in model.backbone.second_norms.parameters():
                    norm.uniform_(0.8, 1.2)
                expected, states = dense(model, self.ids)
                actual = []
                close(model(self.ids, capture=actual), expected)
                close(actual, states)
                for step in range(4, 8):
                    for j in (2, 3):
                        same = actual[step][j].data_ptr() == actual[step - 4][j].data_ptr()
                        self.assertEqual(same, step >= len(writers))

    @torch.inference_mode()
    def test_window_boundary_and_causality(self):
        ref = make_model("R")(self.ids)
        changed = self.ids.clone()
        changed[:, 83:] = (changed[:, 83:] + 1) % 128
        for arm in SPEC:
            with self.subTest(arm=arm):
                model = make_model(arm)
                output = model(self.ids)
                close(output[:, :83], model(changed)[:, :83])
                if arm in ("W", "C", "WS", "D"):
                    close(output[:, :64], ref[:, :64])
                    self.assertGreater((output[:, 64] - ref[:, 64]).abs().max().item(), 1e-7)

    @torch.inference_mode()
    def test_incremental_positions_and_cache_storage(self):
        for arm, (local, _, writers) in SPEC.items():
            # A singleton batch and head can leave a truncated view contiguous
            # while it still owns the old storage. Check the allocation itself.
            for batch, heads in ((2, 4), (1, 1)):
                with self.subTest(arm=arm, batch=batch, heads=heads):
                    model = make_model(arm, heads)
                    ids = self.ids[:batch]
                    full, cache = [], {}
                    logits = model(ids, capture=full)
                    start = 0
                    for end in (63, 64, 65, 70, 143, 144, 208, 209):
                        partial = []
                        out = model(ids[:, start:end], cache=cache, capture=partial)
                        close(out, logits[:, start:end])
                        for i in range(8):
                            close(partial[i][1], full[i][1][:, :, start:end])
                        self.assertEqual(set(cache), set(range(len(writers))))
                        count = nbytes = 0
                        for j, name in enumerate(writers):
                            begin = max(0, end - 64) if name in local else 0
                            count += end - begin
                            self.assertEqual(len(cache[j]), 2)
                            for t, ref in zip(cache[j], full[j][2:]):
                                close(t, ref[:, :, begin:end])
                                self.assertEqual(t.untyped_storage().nbytes(), t.numel() * t.element_size())
                                nbytes += t.untyped_storage().nbytes()
                        self.assertEqual(slots(arm, end), count)
                        self.assertEqual(kv_bytes(arm, end, model.dim, batch, logits.element_size()), nbytes)
                        start = end

    def test_private_initialization_and_gradient_sum(self):
        for arm, (_, split, _) in SPEC.items():
            with self.subTest(arm=arm):
                model = make_model(arm)
                self.assertEqual(set(model.private), set(split))
                self.assertEqual(sum(p.numel() for p in model.private.parameters()), len(split) * model.dim**2)
                for name in split:
                    p = model.private[name].weight
                    original = model.backbone.layers["ABCD".index(name)].wo.weight
                    self.assertNotEqual(p.data_ptr(), original.data_ptr())
                    self.assertTrue(torch.equal(p, original))
                # The dense tied graph is also available for F, which lacks a tied arm.
                ref = make_model(arm)
                expected, _ = dense(ref, self.ids[:, :-1], tied=True)
                actual = model(self.ids[:, :-1])
                close(actual, expected)
                for logits in (expected, actual):
                    F.cross_entropy(logits.flatten(0, 1), self.ids[:, 1:].flatten()).backward()
                grad = {}
                for n, p in model.named_parameters():
                    self.assertIsNotNone(p.grad, n)
                    self.assertTrue(torch.isfinite(p.grad).all() and p.grad.norm() > 0, n)
                    grad[n] = p.grad
                for name in split:
                    key = f"backbone.layers.{'ABCD'.index(name)}.wo.weight"
                    grad[key] = grad[key] + grad.pop(f"private.{name}.weight")
                close(grad, {n: p.grad for n, p in ref.named_parameters() if not n.startswith("private.")})

    def test_cache_validation(self):
        model = make_model("W")
        with self.assertRaises(ValueError):
            model(self.ids, cache={})
        with torch.inference_mode():
            cache = {}
            model(self.ids, cache=cache)
            for bad in ({0: cache[0]}, {**cache, 0: cache[2]}, {**cache, 3: cache[0]}):
                with self.assertRaises(ValueError):
                    model(self.ids[:, :1], cache=bad)


if __name__ == "__main__":
    unittest.main()
