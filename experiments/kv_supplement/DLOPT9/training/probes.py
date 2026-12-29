"""Fixed held-out probes. No optimizer steps, all computations on an FP32 model copy.

Layer numbers are one-based calls. All gradients and attention summaries use only
the final 32 predictions per story. Intervention columns are masked CE minus
unmodified CE, in nats per target. The keys are actual tokens, not padded IDs.
"""
import copy
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


START = 256 * 512 + 1
LOCAL = {"local_last": (5, 6, 7), "local_first": (6, 7, 8), "local_all": (5, 6, 7, 8)}
FIELDS = ("adj_cos", "rel_update", "far", "attn_entropy", "self_mass", "lag",
          "q_cos", "k_cos", "v_cos", "h_cos")
GRAD = ("layer", "group", "cosine", "norm_first", "norm_second",
        "cos_mean", "cos_negative_frac", "n_batches")
CUTS = {f"L{i}": (i,) for i in range(1, 9)}
CUTS.update(L5_7=(5, 6, 7), L5_8=(5, 6, 7, 8), L6_8=(6, 7, 8),
            first4=(1, 2, 3, 4), all8=tuple(range(1, 9)))
SCORES = ("ce128", *CUTS, "last4", "late_minus_early", "L8_minus_L5")


def _examples(valid, limit):
    """Skip the PPL prefix and any story crossing the boundary. Keep first unique stories."""
    data = np.asarray(valid, dtype="<u2").reshape(-1)
    if len(data) < 2:
        raise ValueError("Validation needs at least two tokens")
    offset = START if len(data) >= START + 161 else 0
    begin = offset if not offset or data[offset-1] == 2 else None
    samples = {}
    for pos in range(offset, len(data), 65536):
        for end in np.flatnonzero(data[pos:pos+65536] == 2) + pos:
            end = int(end)
            if begin is not None and end - begin >= 160:
                sid = hashlib.sha256(data[begin:end].tobytes()).hexdigest()
                samples.setdefault(sid, data[end-160:end])
            begin = end + 1
            if len(samples) >= limit:
                break
        if len(samples) >= limit:
            break
    source = "heldout_stories" if offset else "short_stream_stories"
    if not samples:
        # Smoke tests may have very short streams or no full EOS-delimited story.
        source = "smoke_windows"
        size = min(160, len(data)-offset)
        for i in range(offset, len(data)-size+1, size):
            samples[f"window_{i}"] = data[i:i+size]
            if len(samples) >= limit:
                break
    return list(samples), np.stack(list(samples.values())).astype(np.int64), source, offset


def _ce(logits, tokens, n):
    z = logits[:, -n:, :].flatten(0, 1)
    y = tokens[:, -n:].reshape(-1)
    return F.cross_entropy(z, y, reduction="none").reshape(len(tokens), n).mean(1)


def _gradient_stats(a, b, groups):
    # One row per parameter: dot product, squared norm of first and second use.
    xyz = torch.stack([torch.stack((x.flatten().dot(y.flatten()), x.flatten().dot(x.flatten()),
                                    y.flatten().dot(y.flatten()))) for x, y in zip(a, b)])
    xyz = xyz.double().cpu().numpy()
    result = {}
    for name, indices in groups.items():
        dot, xx, yy = xyz[indices].sum(axis=0)
        nx, ny = math.sqrt(xx), math.sqrt(yy)
        result[name] = (float(np.clip(dot / (nx * ny), -1, 1)) if nx and ny else None, nx, ny)
    return result


def _gradients(net, tokens, n):
    """Unroll equal-valued weights to isolate the two uses in the SAME final loss."""
    if net.variant in ("std4", "std8"):
        return []
    original = net.backbone.layers
    second = copy.deepcopy(original)
    first_params, second_params, groups = [], [], {}
    for i, (a, b) in enumerate(zip(original, second), 1):
        for group, names in (("q", ("wq",)), ("o", ("wo",)), ("ffn", ("gate", "up", "down"))):
            for name in names:
                j = len(first_params)
                groups.setdefault((i, group), []).append(j)
                groups.setdefault((0, group), []).append(j)
                first_params.append(getattr(a, name).weight.requires_grad_(True))
                second_params.append(getattr(b, name).weight.requires_grad_(True))
    params = first_params + second_params
    sums = [torch.zeros_like(p) for p in params]
    batch_stats = {key: [] for key in groups}
    for start in range(0, len(tokens), 2):
        subset = tokens[start:start+2]
        logits = net(subset[:, :-1], split=second)
        if start == 0:
            with torch.no_grad():
                torch.testing.assert_close(logits[:, -n:], net(subset[:, :-1])[:, -n:],
                                           rtol=2e-5, atol=2e-5)
        loss = _ce(logits, subset, n).mean()
        grads = torch.autograd.grad(loss, params)
        for total, g in zip(sums, grads):
            total.add_(g, alpha=len(subset) / len(tokens))
        batch = _gradient_stats(grads[:len(first_params)], grads[len(first_params):], groups)
        for key, (cos, _, _) in batch.items():
            if cos is not None:
                batch_stats[key].append(cos)
        del grads, loss, logits
    stats = _gradient_stats(sums[:len(first_params)], sums[len(first_params):], groups)
    rows = []
    for (layer, group), (cos, n1, n2) in stats.items():
        values = batch_stats[layer, group]
        rows.append(dict(layer=layer, group=group, cosine=cos, norm_first=n1, norm_second=n2,
                         cos_mean=float(np.mean(values)) if values else None,
                         cos_negative_frac=float(np.mean(np.asarray(values) < 0)) if values else None,
                         n_batches=len(values)))
    return rows


def _layers(net, x, captured, n, cutoff, stories):
    pos = torch.arange(x.shape[1], device=x.device)
    query = pos[-n:]
    distance = query[:, None] - pos[None, :]
    prev = net.embed(x)[:, -n:]
    rows = []
    for i, (out, q, k, v) in enumerate(captured, 1):
        h = out[:, -n:]
        blocked = distance < 0
        if i in LOCAL.get(net.variant, ()):
            blocked = blocked | (distance >= 64)
        scores = q[:, :, -n:] @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
        w = scores.masked_fill(blocked, -torch.inf).softmax(-1)
        values = [
            F.cosine_similarity(h, prev, dim=-1).mean(1),
            (h-prev).norm(dim=(1, 2)) / prev.norm(dim=(1, 2)).clamp_min(1e-12),
            w[..., :cutoff].sum(-1).mean((1, 2)),
            -(w * w.clamp_min(1e-30).log()).sum(-1).mean((1, 2)),
            w[..., -n:].diagonal(dim1=-2, dim2=-1).mean((1, 2)),
            (w * distance).sum(-1).mean((1, 2)),
        ]
        if i > 4 and net.variant != "std8":
            h1, q1, k1, v1 = captured[i-5]
            for a, b in ((q, q1), (k, k1), (v, v1)):
                values.append(F.cosine_similarity(a[:, :, -n:], b[:, :, -n:], dim=-1).mean((1, 2)))
            values.append(F.cosine_similarity(h, h1[:, -n:], dim=-1).mean(1))
        for sid, row in zip(stories, torch.stack(values, dim=1).cpu().tolist()):
            rows.append(dict(story=sid, layer=i, **dict(zip(FIELDS, row))))
        prev = h
    return rows


@torch.no_grad()
def _measure(net, tokens, stories, n, cutoff, final):
    layers, scores = [], []
    for start in range(0, len(tokens), 4):
        batch, ids = tokens[start:start+4], stories[start:start+4]
        x = batch[:, :-1]
        cap = []
        ce = _ce(net(x, capture=cap), batch, n)
        layers.extend(_layers(net, x, cap, n, cutoff, ids))
        if not final:
            continue
        tests = {"ce128": ce}
        for name, calls in CUTS.items():
            if max(calls) <= len(cap):
                masked = net(x, blocks={i: cutoff for i in calls})
                tests[name] = _ce(masked, batch, n) - ce
                del masked
        if "L5_8" in tests:
            tests["last4"] = tests["L5_8"]
            tests["late_minus_early"] = tests["last4"] - tests["first4"]
            tests["L8_minus_L5"] = tests["L8"] - tests["L5"]
        for sid, row in zip(ids, torch.stack(list(tests.values()), dim=1).cpu().tolist()):
            scores.append(dict(story=sid, **dict(zip(tests, row))))
    return layers, scores


def _mean(rows, fields):
    result = {"n": len(rows)}
    for key in fields:
        if key in rows[0]:
            result[key] = float(np.mean([r[key] for r in rows]))
    return result


@torch.inference_mode(False)
def probe(model, valid, run, step, final=False):
    """Rank zero only. No state or gradients are changed on the training model."""
    model = getattr(model, "module", model)
    device = next(model.parameters()).device
    stories, chunks, source, offset = _examples(valid, 256 if final else 8)
    tokens = torch.from_numpy(chunks).to(device)
    n = min(32, tokens.shape[1]-1)
    cutoff = min(96, tokens.shape[1]-1-n)
    with torch.autocast(device_type=device.type, enabled=False), torch.enable_grad():
        net = copy.deepcopy(model).float().eval().requires_grad_(False)
        gradients = _gradients(net, tokens[:8], n)
        layer_data, scores = _measure(net, tokens, stories, n, cutoff, final)
    def layer_means(rows):
        return [dict(layer=i, **_mean([r for r in rows if r["layer"] == i], FIELDS))
                for i in sorted({r["layer"] for r in rows})]
    fixed_ids = set(stories[:8])
    fixed = layer_means([r for r in layer_data if r["story"] in fixed_ids])
    dest = Path(run) / f"probe_{step:05d}"
    dest.mkdir(parents=True, exist_ok=True)
    def write(name, columns, rows):
        with (dest / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=("variant", "step", *columns))
            writer.writeheader()
            for row in rows:
                writer.writerow(dict(variant=model.variant, step=step, **row))
    write("grad.csv", GRAD, gradients)
    write("layers.csv", ("layer", "n", *FIELDS), layer_means(layer_data))
    write("layers_fixed.csv", ("layer", "n", *FIELDS), fixed)
    if final:
        write("interventions.csv", ("story", *SCORES), scores)
        write("summary.csv", ("n", *SCORES), [_mean(scores, SCORES)])
        write("layer_by_story.csv", ("story", "layer", *FIELDS), layer_data)
    meta = dict(variant=model.variant, step=step, final=bool(final), source=source,
                offset=offset, n=len(stories), targets=n, far_prefix=cutoff, eos=2,
                grad_story_ids=stories[:8], grad_batch_size=2, input_length=chunks.shape[1]-1,
                story_id="SHA256 over full story <u2 token bytes excluding EOS, or smoke window",
                cross_round="call i vs i-4, final query positions, actual K and V read; forced reuse may yield 1",
                grad="cosine of mean gradients; layer 0 concatenates physical layers by group. cos_mean and cos_negative_frac use nonzero batch pairs.",
                mask="last targets queries blocked from keys [0,far_prefix); all score columns except ce128 are CE differences")
    (dest / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
