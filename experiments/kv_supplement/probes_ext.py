"""P0-2/3: fixed, held-out FP32 diagnostics. No optimizer or parameter updates.

Usage: python probes_ext.py --part p02 --weights runs --data corpus --out results/p02
The only production input is the original seed-9 checkpoint + validated token stream.
"""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent / "DLOPT9"
sys.path.insert(0, str(ROOT / "training"))
from net import LM
from probes import START, _examples, _ce, _gradient_stats
from train import digest

MODELS = {"p02": ("yoco", "loop", "replay", "std8"),
          "p03": ("std8", "loop", "loop_norm", "yoco", "replay")}
N, Q, CUT = 256, 32, 96
TS = time.monotonic()


def progress(fraction, label):
    print(json.dumps(dict(progress=round(fraction * 100, 2), step_text=label,
                          speed_text=f"{time.monotonic()-TS:.0f} s"), ensure_ascii=False),
          flush=True)


def readref(name):
    with (ROOT / "data" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def writecsv(dest, name, rows):
    if not rows:
        raise ValueError(f"No observations: {name}")
    p = dest / (name + ".csv")
    tmp = p.with_suffix(".csv.tmp")
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with tmp.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        for row in rows:
            if any(isinstance(v, (int, float)) and not math.isfinite(v) for v in row.values()):
                raise ValueError(f"Non-finite value: {name}")
            wr.writerow(row)
    os.replace(tmp, p)


def find_checkpoint(root, variant):
    for tag in (variant + "_s9", variant):
        for path in (root / tag / "last.pt", root / (tag + ".pt")):
            if path.is_file():
                return path
    raise FileNotFoundError(f"No last.pt for {variant} in {root}")


def load_model(weights, variant, ref, device):
    p = find_checkpoint(weights, variant)
    state = torch.load(p, map_location="cpu", weights_only=True)
    cfg = state["config"]
    expected = dict(variant=variant, seed=9, steps=5000, seq=512, global_batch=64,
                    precision="bf16", lr=3e-4,
                    **{k: ref[k] for k in ("train_sha256", "validation_sha256", "tokenizer_sha256")})
    mismatch = [k for k, val in expected.items() if cfg.get(k) != val]
    if mismatch or state["step"] != 5000:
        raise ValueError(f"{p}: configuration mismatch {mismatch}, step={state['step']}")
    model = LM(variant)
    model.load_state_dict(state["model"], strict=True)
    del state
    return model.float().eval().requires_grad_(False).to(device), digest(p)


def heldout(data, ref, device):
    path = data / "validation.bin"
    if digest(path) != ref["validation_sha256"]:
        raise ValueError("validation.bin differs from the seed-9 report")
    valid = np.memmap(path, mode="r", dtype="<u2")
    stories, chunks, source, offset = _examples(valid, N)
    if source != "heldout_stories" or offset != START or chunks.shape != (N, 160):
        raise ValueError("Invalid probe split, smoke windows forbidden")
    return stories, torch.from_numpy(chunks).to(device)


def start_windows(data, stories, tails):
    """Recover full-story starts in exactly the established probe order."""
    valid = np.memmap(data / "validation.bin", mode="r", dtype="<u2")
    begin = START if valid[START-1] == 2 else None
    starts = {}
    wanted = set(stories)
    for pos in range(START, len(valid), 65536):
        for end in np.flatnonzero(valid[pos:pos+65536] == 2) + pos:
            end = int(end)
            if begin is not None and end-begin >= 160:
                story = valid[begin:end]
                sid = hashlib.sha256(story.tobytes()).hexdigest()
                if sid in wanted and sid not in starts:
                    starts[sid] = (story[:160], story[-160:], len(story))
            begin = end + 1
            if len(starts) == len(stories):
                break
        if len(starts) == len(stories):
            break
    if list(starts) != stories:
        raise ValueError("Story starts do not match the report's IDs and order")
    head, tail, lengths = zip(*(starts[s] for s in stories))
    np.testing.assert_array_equal(np.stack(tail), tails.cpu().numpy())
    return torch.from_numpy(np.stack(head).astype(np.int64)).to(tails.device), lengths


@torch.no_grad()
def start_attention(m, tokens, stories, lengths, draws, old, tick):
    """A descriptive control. Target positions change, so no causal claims."""
    pos = torch.arange(159, device=tokens.device)
    disallowed = pos[None, :] > pos[-Q:, None]
    first_ids = tokens[:, 0].tolist()
    raw, means = [], []
    by_tail = {(r["story"], r["layer"]): r for r in old}
    for start in range(0, len(tokens), 8):
        batch = tokens[start:start+8]
        cap = []
        m.backbone(m.embed(batch[:, :-1]), capture=cap)
        for i, (_, q, k, v) in enumerate(cap, 1):
            a = q[:, :, -Q:] @ k.transpose(-1, -2) / math.sqrt(q.size(-1))
            w = a.masked_fill(disallowed, -torch.inf).softmax(-1)
            mag = w * v.norm(dim=-1)[:, :, None, :]
            share = ratio(mag, mag.sum(-1, keepdim=True))
            def mass(x, n):
                return x[..., :n].sum(-1).mean((1, 2))
            metrics = dict(first1=mass(w, 1), first4=mass(w, 4), first8=mass(w, 8),
                           next8=w[..., 8:16].sum(-1).mean((1, 2)), far=mass(w, CUT),
                           first1_gt_half=(w[..., 0] > .5).float().mean((1, 2)),
                           contrib_first8=mass(share, 8), contrib_prefix=mass(share, CUT))
            vals = torch.stack(list(metrics.values()), dim=1).cpu().tolist()
            for j, row in enumerate(vals, start):
                raw.append(dict(variant=m.variant, story=stories[j], layer=i, story_length=lengths[j],
                                first_token_id=first_ids[j], **dict(zip(metrics, row))))
        tick(min(start+8, len(tokens))/len(tokens))
    for i in range(1, 9):
        subset = [r for r in raw if r["layer"]==i]
        if [r["story"] for r in subset] != stories:
            raise ValueError("Mismatched start-window pairing")
        summary = dict(variant=m.variant, layer=i, n=len(stories), kv_source=source_index(m, i))
        for name in metrics:
            x = np.array([r[name] for r in subset])
            summary[name] = float(x.mean())
            if name in ("first1", "first4", "first8", "far"):
                delta = x - np.array([by_tail[sid, i][name] for sid in stories])
                label = name + "_start_minus_tail"
                summary[label] = float(delta.mean())
                summary[label + "_lo"], summary[label + "_hi"] = boot(delta, draws)
        means.append(summary)
    return dict(story_starts=means, story_starts_by_story=raw)


def logits(m, x, **kw):
    # Same LM as in training, project only the 32 query positions used by CE.
    h = m.backbone(m.embed(x), **kw)[:, -Q:]
    z = m.norm(h)
    return F.linear(z, m.embed.weight), z


def norm_batch(x):
    return x.flatten(1).norm(dim=1)


def ratio(x, y):
    return x / y.clamp_min(1e-30)


def check_error(name, actual, ref, limit=1e-3):
    diff = float(np.max(np.abs(np.asarray(actual) - np.asarray(ref))))
    if not math.isfinite(diff) or diff > limit:
        raise ValueError(f"{name} mismatch with the report: max error {diff:g} > {limit:g}")
    return diff


def resamples(stories):
    ids = np.argsort(stories)
    rng = random.Random(966)
    return ids[np.array([rng.choices(range(len(ids)), k=len(ids)) for _ in range(5000)])]


def boot(x, draws):
    lo, hi = np.quantile(np.asarray(x)[draws].mean(1), [.025, .975])
    return float(lo), float(hi)


def source_index(model, call):
    if call <= model.kv_groups:
        return call
    return call - 4 if model.variant == "replay" else 4


@torch.no_grad()
def attention_batch(m, batch):
    x = batch[:, :-1]
    cap = []
    z, u = logits(m, x, capture=cap)
    ce = _ce(z, batch, Q)
    logp = z.log_softmax(-1)
    prob = logp.exp()
    pos = torch.arange(x.size(1), device=x.device)
    causal = pos[None, :] <= pos[-Q:, None]
    prev = m.embed(x[:, -Q:])
    for i, (h, q, k, v) in enumerate(cap, 1):
        # All P0-2 variants are global, causal. Index the actual cached, rotated K.
        a = q[:, :, -Q:] @ k.transpose(-1, -2) / math.sqrt(q.size(-1))
        a = a.masked_fill(~causal, -torch.inf)
        w = a.softmax(-1)
        vn = v.norm(dim=-1)
        mag = w * vn[:, :, None, :]
        shares = ratio(mag, mag.sum(-1, keepdim=True))
        prefix = w[..., :CUT] @ v[:, :, :CUT]
        nearby = w[..., CUT:] @ v[:, :, CUT:]
        # Recompute softmax rather than divide by a potentially tiny (1 - a_prefix).
        blocked = a[..., CUT:].softmax(-1) @ v[:, :, CUT:]
        layer = m.backbone.layers[(i-1) % len(m.backbone.layers)]

        def project(t):
            return layer.wo(t.transpose(1, 2).reshape_as(prev))

        def mass(t, n):
            return t[..., :n].sum(-1).mean((1, 2))

        f = project(prefix)
        r = project(nearby)
        d = f + r - project(blocked)
        masked, um = logits(m, x, blocks={i: CUT})
        inc = _ce(masked, batch, Q) - ce
        kl = (prob * (logp - masked.log_softmax(-1))).sum(-1).mean(-1)
        fields = dict(ce=ce, first1=mass(w, 1), first4=mass(w, 4), first8=mass(w, 8),
                      next8=w[..., 8:16].sum(-1).mean((1, 2)), far=mass(w, CUT),
                      first1_gt_half=(w[..., 0] > .5).float().mean((1, 2)),
                      v_prefix=vn[..., :CUT].mean((1, 2)), v_near=vn[..., CUT:].mean((1, 2)),
                      contrib_prefix=mass(shares, CUT), contrib_near=shares[..., CUT:].sum(-1).mean((1, 2)),
                      contrib_first8=mass(shares, 8),
                      prefix_coherence=ratio(prefix.norm(dim=-1), mag[..., :CUT].sum(-1)).mean((1, 2)),
                      projected_prefix=norm_batch(f), projected_near=norm_batch(r),
                      projected_change_abs=norm_batch(d),
                      projected_change=ratio(norm_batch(d), norm_batch(prev)),
                      last_norm_change=ratio(norm_batch(u-um), norm_batch(u)),
                      kl=kl, delta_ce=inc)
        if m.variant == "yoco" and i in (5, 8):
            for n in (1, 4, 8):
                sub, _ = logits(m, x, blocks={i: n})
                fields[f"mask_first{n}"] = _ce(sub, batch, Q) - ce
        # Keep the value distribution across individual story-head pairs at every key.
        profile = torch.stack((vn, w.mean(-2), mag.mean(-2), shares.mean(-2)), dim=-1)
        yield i, {key: val for key, val in zip(fields, torch.stack(list(fields.values())).cpu().numpy())}, profile.cpu().numpy()
        prev = h[:, -Q:]


def attention(m, tokens, stories, draws, interventions, far_ref, tick):
    parts = {i: [] for i in range(1, 9)}
    profiles = {i: [] for i in parts}
    for start in range(0, len(tokens), 8):
        for i, data, profile in attention_batch(m, tokens[start:start+8]):
            parts[i].append(data)
            profiles[i].append(profile)
        tick(min(start + 8, len(tokens)) / len(tokens))
    rows, raw, positions, heads, paired = [], [], [], [], []
    values = {}
    variant = m.variant
    for i, chunks in parts.items():
        a = {k: np.concatenate([p[k] for p in chunks]).astype(float) for k in chunks[0]}
        values[i] = a
        keys = dict(variant=variant, layer=i, kv_source=source_index(m, i))
        row = dict(**keys, n=len(stories), **{k: float(v.mean()) for k, v in a.items()})
        for k, ref in (("ce", [float(r["ce128"]) for r in interventions]),
                       ("delta_ce", [float(r[f"L{i}"]) for r in interventions]),
                       ("far", [far_ref[sid, i] for sid in stories])):
            row[k + "_max_error"] = check_error(f"{variant} L{i} {k}", a[k], ref)
        row["delta_lo"], row["delta_hi"] = boot(a["delta_ce"], draws)
        row["delta_positive"] = int((a["delta_ce"] > 0).sum())
        for k in ("mask_first1", "mask_first4", "mask_first8"):
            if k in a:
                row[k + "_lo"], row[k + "_hi"] = boot(a[k], draws)
        rows.append(row)
        raw.extend(dict(**keys, story=sid, **{k: float(v[j]) for k, v in a.items()})
                   for j, sid in enumerate(stories))
        profile = np.concatenate(profiles[i], axis=0).astype(float)
        vn = profile[..., 0]
        d = np.quantile(vn, [.05, .5, .95], axis=(0, 1))
        mean = profile.mean((0, 1))
        for j, (nv, weight, mag, frac) in enumerate(mean):
            positions.append(dict(**keys, position=j, v_mean=nv, v_sd=vn[..., j].std(ddof=1),
                                  v_p05=d[0, j], v_p50=d[1, j], v_p95=d[2, j],
                                  attn=weight, weighted_v=mag, contrib=frac))
        for j, head in enumerate(profile.mean(0), 1):
            heads.append(dict(**keys, head=j, first1=head[0, 1], first4=head[:4, 1].sum(),
                              first8=head[:8, 1].sum(), far=head[:CUT, 1].sum(),
                              contrib_prefix=head[:CUT, 3].sum()))
    for k in ("first1", "first4", "first8", "far", "contrib_prefix", "projected_change",
              "last_norm_change", "kl", "delta_ce", "mask_first1", "mask_first4", "mask_first8"):
        if k in values[5]:
            diff = values[8][k] - values[5][k]
            lo, hi = boot(diff, draws)
            paired.append(dict(variant=variant, metric=k, contrast="L8-L5", n=len(stories),
                               mean=float(diff.mean()), lo=lo, hi=hi, n_positive=int((diff>0).sum())))
    return dict(attention=rows, attention_by_story=raw, value_positions=positions,
                attention_by_head=heads, attention_paired=paired)


class Spectrum:
    """Singular values recovered from the small feature Gram matrix, all 159 positions."""
    def __init__(self, dim, device):
        self.gram = torch.zeros((dim, dim), dtype=torch.float64, device=device)
        self.total = torch.zeros(dim, dtype=torch.float64, device=device)
        self.count = 0

    def add(self, x):
        a = x.flatten(0, 1).double()
        self.gram.addmm_(a.T, a)
        self.total.add_(a.sum(0))
        self.count += len(a)

    def summary(self, variant, name):
        g = self.gram.cpu()
        t = self.total.cpu()
        spectra = []
        for matrix in (g, g - torch.outer(t, t) / self.count):
            eig = torch.linalg.eigvalsh(matrix)
            if eig[0] < -1e-9 * eig[-1] or eig[-1] <= 0:
                raise ValueError(f"Invalid spectrum {name}")
            spectra.append(eig.flip(0).clamp_min(0).sqrt().numpy())
        s, sc = spectra

        def rank(v):
            p = v[v > 0] / v.sum()
            return float(np.exp(-(p * np.log(p)).sum()))

        keys = dict(variant=variant, matrix=name)
        row = dict(**keys, rows=self.count, cols=len(s), effective_rank=rank(s),
                   centered_rank=rank(sc), top1_energy=float(s[0]**2/(s @ s)),
                   top10_energy=float(s[:10] @ s[:10]/(s @ s)))
        curve = [dict(**keys, index=j+1, sigma=float(v), sigma_centered=float(w),
                      relative=float(v/s[0]), relative_centered=float(w/sc[0]))
                 for j, (v, w) in enumerate(zip(s, sc))]
        return row, curve


def norm_parameters(m):
    rows = []
    for i in range(4):
        a = m.backbone.layers[i]
        b = m.backbone.layers[i+4] if m.variant == "std8" else a
        norms = (b.norm1, b.norm2) if m.backbone.second_norms is None else m.backbone.second_norms[i]
        for j, (n1, n2) in enumerate(zip((a.norm1, a.norm2), norms), 1):
            x, y = n1.weight, n2.weight
            rows.append(dict(variant=m.variant, first_layer=i+1, second_layer=i+5, norm=j,
                             tied=x is y, rms_first=x.square().mean().sqrt().item(),
                             rms_second=y.square().mean().sqrt().item(),
                             relative_l2=ratio((y-x).norm(), x.norm()).item(),
                             cosine=F.cosine_similarity(x, y, dim=0).item()))
    return rows


@torch.no_grad()
def activations(m, tokens, stories, interventions, tick):
    # Retain token-level RMS for percentiles, with a separate all-position summary.
    stats = {i: [] for i in range(1, 9)}
    hm = {name: Spectrum(m.dim, tokens.device) for name in ("H4", "H8", "K_D", "V_D")}
    ces = []
    for start in range(0, len(tokens), 8):
        batch = tokens[start:start+8]
        cap = []
        z, _ = logits(m, batch[:, :-1], capture=cap)
        ces.append(_ce(z, batch, Q).cpu().numpy())
        for i, (h, _, _, _) in enumerate(cap, 1):
            rms = h.square().mean(-1).sqrt()
            mag = h.abs()
            outliers = (mag > 6*rms[..., None]).float().mean(-1)
            stats[i].append(torch.stack((rms, mag.amax(-1), outliers), -1).cpu().numpy())
        hm["H4"].add(cap[3][0])
        hm["H8"].add(cap[7][0])
        for j, name in ((2, "K_D"), (3, "V_D")):
            hm[name].add(cap[3][j].transpose(1, 2).flatten(2))
        tick(.9 * min(start+8, len(tokens))/len(tokens))
    ce_error = check_error(m.variant + " CE", np.concatenate(ces),
                           [float(r["ce128"]) for r in interventions])
    layers, raw, ranks, curves = [], [], [], []
    for i, parts in stats.items():
        full = np.concatenate(parts, axis=0).astype(float)
        tail = full[:, -Q:]
        keys = dict(variant=m.variant, layer=i)
        rms = np.sqrt(np.mean(tail[..., 0] ** 2))
        layers.append(dict(**keys, rms=float(rms), max_abs=float(tail[..., 1].max()),
                           outlier_frac=float(tail[..., 2].mean()),
                           token_rms_mean=float(tail[..., 0].mean()),
                           token_rms_p50=float(np.median(tail[..., 0])),
                           token_rms_p95=float(np.quantile(tail[..., 0], .95)),
                           rms_all=float(np.sqrt(np.mean(full[..., 0]**2))),
                           max_abs_all=float(full[..., 1].max()),
                           outlier_frac_all=float(full[..., 2].mean()),
                           rms_ratio_to_first=float(rms/layers[i-5]["rms"]) if i>4 else None,
                           ce_max_error=ce_error))
        raw.extend(dict(**keys, story=sid, rms=np.sqrt(np.mean(a[:, 0]**2)), max_abs=a[:, 1].max(),
                        outlier_frac=a[:, 2].mean()) for sid, a in zip(stories, tail))
    for name, accumulator in hm.items():
        row, curve = accumulator.summary(m.variant, name)
        ranks.append(row)
        curves.extend(curve)
    tick(1.)
    return dict(activations=layers, activations_by_story=raw, ranks=ranks,
                spectra=curves, norm_parameters=norm_parameters(m))


def gradients(m, tokens, stories, ref_rows, tick):
    """Split equal-valued weights like probes._gradients, and identify the KV bypass.

    At H4 the computation is a DAG with two exits from round one: H4 and
    (if shared) cached K,V. A VJP through H4 alone recovers the H4 contribution.
    Subtract it from the total first-use gradient to recover the KV-only path.
    Vector components may reinforce or oppose each other, norms are not additive.
    """
    original = m.backbone.layers
    second = copy.deepcopy(original)
    first_w, second_w, groups, inactive = [], [], {}, set()
    for i, (a, b) in enumerate(zip(original, second), 1):
        for name, fields in (("q", ("wq",)), ("o", ("wo",)), ("ffn", ("gate", "up", "down")),
                             ("k", ("wk",)), ("v", ("wv",))):
            for attr in fields:
                j = len(first_w)
                groups.setdefault((i, name), []).append(j)
                groups.setdefault((0, name), []).append(j)
                if name in ("k", "v") and m.variant != "loop":
                    inactive.add(j)
                first_w.append(getattr(a, attr).weight.requires_grad_(True))
                second_w.append(getattr(b, attr).weight.requires_grad_(True))
    total, later, via_h4 = [[torch.zeros_like(w) for w in first_w] for _ in range(3)]
    batches, tiny, rows, writers = [], [], [], []
    vals = {k: [] for k in groups}
    n = len(first_w)
    if len(tokens) % 2 or len(tokens) < 8:
        raise ValueError("Need at least four pairs of stories")

    def labels(i, group):
        return dict(variant=m.variant, layer=i, physical="ABCD"[i-1] if i else "ALL", group=group)

    for start in range(0, len(tokens), 2):
        b = tokens[start:start+2]
        cap = []
        z, _ = logits(m, b[:, :-1], split=second, capture=cap)
        loss = _ce(z, b, Q).mean()
        h4 = cap[3][0]
        g = torch.autograd.grad(loss, first_w + second_w + [h4],
                                allow_unused=True, retain_graph=True)
        gx = g[:n]
        gy = g[n:2*n]
        if any(x is None for x in gx) or {i for i, y in enumerate(gy) if y is None} != inactive:
            raise RuntimeError("Unexpected gradient connectivity")
        gh = torch.autograd.grad(h4, first_w, grad_outputs=g[-1].detach())
        gy = [torch.zeros_like(x) if y is None else y for x, y in zip(gx, gy)]
        if start == 0:
            # Both the forward pass and the sum of gradients must match the tied graph.
            z_ref, _ = logits(m, b[:, :-1])
            torch.testing.assert_close(z, z_ref, rtol=2e-5, atol=2e-5)
            tied = torch.autograd.grad(_ce(z_ref, b, Q).mean(), first_w)
            for x, y, t, vjp in zip(gx, gy, tied, gh):
                torch.testing.assert_close(x+y, t, rtol=3e-4, atol=3e-6)
                if m.variant == "loop":
                    torch.testing.assert_close(x, vjp, rtol=2e-5, atol=2e-6)
            del tied, z_ref
        for sums, src in ((total, gx), (later, gy), (via_h4, gh)):
            for t, x in zip(sums, src):
                t.add_(x, alpha=2/len(tokens))
        stat = _gradient_stats(gx, gy, groups)
        for (i, group), (rho, n1, n2) in stat.items():
            if rho is not None:
                vals[i, group].append(rho)
            called = groups[i, group][0] not in inactive
            batches.append(dict(**labels(i, group), batch=start//2+1, story1=stories[start],
                                story2=stories[start+1], cosine=rho, norm_first=n1,
                                norm_second=n2 if called else None, norm_ratio=n1/n2 if n2 else None))
        if start + 2 == 8:
            # Compare the old eight-story anchor to the source table before expanding.
            short = _gradient_stats(total, later, groups)
            for (i, group), (rho, n1, n2) in short.items():
                if group in ("k", "v"):
                    continue
                numbers = dict(cosine=rho, norm_first=n1*len(tokens)/8,
                               norm_second=n2*len(tokens)/8)
                if ref_rows is not None:
                    r = ref_rows[i, group]
                    if not all(np.isclose(numbers[k], float(r[k]), atol=2e-4, rtol=2e-3)
                               for k in numbers):
                        raise ValueError(f"{m.variant} {i} {group}: 8-story gradient mismatch")
                tiny.append(dict(**labels(i, group), **numbers))
        del cap, z, loss, h4, gx, gy, g, gh
        tick((start+2)/len(tokens))

    comparisons = _gradient_stats(total, later, groups)
    exits = _gradient_stats(via_h4, [x-y for x, y in zip(total, via_h4)], groups)
    for (i, group), (rho, n1, n2) in comparisons.items():
        path_cos, nh, nk = exits[i, group]
        called = groups[i, group][0] not in inactive
        if m.variant == "loop" and nk > 2e-5 * n1 + 1e-6:
            raise ValueError("Unexpected KV bypass in loop")
        cs = np.asarray(vals[i, group])
        row = dict(**labels(i, group), cosine=rho, norm_first=n1, norm_second=n2 if called else None,
                   norm_ratio=n1/n2 if n2 else None, cos_mean=float(cs.mean()) if cs.size else None,
                   cos_negative_frac=float((cs < 0).mean()) if cs.size else None,
                   n_batches=len(tokens)//2, n_valid_cosines=len(cs), norm_h4_path=nh,
                   norm_kv_path=nk, kv_to_first=nk/n1 if n1 else None,
                   paths_cosine=path_cos if min(nk, nh) > 1e-8*max(n1, 1e-12) else None)
        (writers if group in ("k", "v") else rows).append(row)
    m.requires_grad_(False)
    return dict(gradients=rows, writer_gradients=writers, gradient_batches=batches,
                gradient_anchor8=tiny)


def explain(part, table):
    if part == "p02":
        a, b = [r for r in table["attention"] if r["variant"] == "yoco" and r["layer"] in (5, 8)]
        d = next(x for x in table["attention_paired"] if x["variant"] == "yoco" and x["metric"] == "delta_ce")
        uniform = np.mean(1/np.arange(128, 160))
        verdict = "包含零" if d["lo"] <= 0 <= d["hi"] else "不含零"
        return dict(headline=f"yoco L5 / L8 的前缀注意力为 {a['far']:.2%} / {b['far']:.2%}，"
                             f"加权 V 范数占比 {a['contrib_prefix']:.2%} / {b['contrib_prefix']:.2%}，"
                             f"遮挡 ΔCE 为 {a['delta_ce']:+.5f} / {b['delta_ce']:+.5f} nat。",
                    findings=[
                        f"yoco 的 L5 和 L8 同读第四次调用的 V。前 96 位与后 63 位的平均头内范数分别为 "
                        f"{a['v_prefix']:.4g}、{a['v_near']:.4g}。V 本身在两次读取时完全相同。",
                        f"窗口首位注意力为 {a['first1']:.2%} / {b['first1']:.2%}，均匀因果基线为 {uniform:.2%}。"
                        f"单独遮掉首 8 位改变 CE {a['mask_first8']:+.5f} / {b['mask_first8']:+.5f} nat。"
                        "取的是完整故事的末 160 个 token，窗口首位可能在句中，不保证对应 BOS 或句首。",
                        f"遮挡前 96 位并重新归一化后，输出投影的变动相对输入残差为 "
                        f"{a['projected_change']:.3%} / {b['projected_change']:.3%}，"
                        f"末层归一化隐状态相对变动为 {a['last_norm_change']:.3%} / {b['last_norm_change']:.3%}，"
                        f"预测 KL 为 {a['kl']:.5f} / {b['kl']:.5f} nat。"
                        "注意力质量、向量叠加、输出投影及下游传播各自会影响结果。范数占比不能替代遮挡效应。",
                        f"L8 减 L5 的遮挡增量为 {d['mean']:+.5f} nat，"
                        f"故事级配对 95% 区间 [{d['lo']:+.5f}, {d['hi']:+.5f}] {verdict}，"
                        f"{d['n_positive']}/{d['n']} 篇为正。只干预末 32 个查询的直接读取，其他路径仍可携带前缀信息。"],
                    definitions=[
                        "far = 对各头及末 32 个查询平均的前 96 个键的注意力质量。前缀位置从 0 开始。",
                        "v_prefix 与 v_near 分别平均全部 [0,96)、[96,159) 键和头的 ||V_j||₂。"
                        "value_positions 中每个位点的分位数跨 256 篇故事及 8 个头。",
                        "contrib_prefix / near = 每个头、查询内按区域求和 a_tj ||V_j||₂，"
                        "除以对全部可见键的同类和，再平均。prefix_coherence 为前缀向量和范数与范数和之比。",
                        "projected_change = ||W_O concat((A−A_mask)V)||_F / ||h_prev||_F。"
                        "last_norm_change 比较最终 RMSNorm 输出。KL 方向为原分布到遮挡分布。",
                        "区间按故事 ID 排序后用 random.Random(966) 重抽 5000 次，等尾百分位，"
                        "仅覆盖故事抽样，未进行多重比较校正。"], uniform_first1=float(uniform))
    ranks = {(r["variant"], r["matrix"]): r for r in table["ranks"]}
    rms = {(r["variant"], r["layer"]): r["rms"] for r in table["activations"]}
    y = {g["group"]: g for g in table["gradients"] if g["variant"] == "yoco" and g["layer"] == 0}
    writer = {g["group"]: g for g in table["writer_gradients"] if g["variant"] == "yoco" and g["layer"] == 4}
    return dict(headline=f"yoco H4 / H8 有效秩 {ranks['yoco','H4']['effective_rank']:.1f} / "
                         f"{ranks['yoco','H8']['effective_rank']:.1f}，64 篇故事的 Q / O / FFN 汇总梯度余弦 "
                         + " / ".join(f"{y[k]['cosine']:.4f}" for k in ("q", "o", "ffn")) + "。",
                findings=[
                    f"末 32 位 L8/L4 的隐状态 RMS 比值在 loop 与 loop_norm 中分别为 "
                    f"{rms['loop',8]/rms['loop',4]:.3f} 和 {rms['loop_norm',8]/rms['loop_norm',4]:.3f}。"
                    "分轮 RMSNorm 可分别调整通道增益，尺度差与增益差仅提供相关证据，无法单独解释 PPL 变化。",
                    "各模型 H8/H4 有效秩比为 " + "、".join(
                        f"{v} {ranks[v,'H8']['effective_rank']/ranks[v,'H4']['effective_rank']:.3f}"
                        for v in MODELS["p03"]) + "。有效秩反映整个样本的谱集中度，不能单凭这一数值判定表示坍缩。",
                    f"yoco 首轮 D 的 K / V 权重经第二轮共享读取回传的梯度范数与首轮总梯度范数之比分别为 "
                    f"{writer['k']['kv_to_first']:.3f} / {writer['v']['kv_to_first']:.3f}。"
                    "经 H4 和经 KV 的梯度可相互抵消，故该比值可能超过 1。"],
                definitions=[
                    "rms = 末 32 个查询全部隐状态元素的均方根，max_abs 为绝对极值，"
                    "outlier_frac 按 |h_tj| > 6 × 同一 token 的 RMS 计算。后缀 _all 使用全部 159 个输入位置。",
                    "H4、H8、K_D、V_D 均为 256×159 行、512 列的拼接矩阵。K_D 为 RoPE 后的键，"
                    "V_D 与 K_D 均来自第一次 D 写入，各头按特征维拼接。对照组也测相同调用，无需实际复用。",
                    "有效秩 exp(−Σp log p)，p_i = σ_i / Σσ_j，由双精度 Gram 矩阵计算。"
                    "主结果未中心化，centered_rank 去除了跨行均值。",
                    "沿用原报告两篇一批，使用前 64 篇共 2048 个目标。解开等值权重并保留同一终损失。"
                    "cosine 为均值梯度的余弦，norm_ratio = ||g1||₂/||g2||₂，"
                    "cos_mean 为非零小批余弦的均值。layer=0 按组拼接所有物理层。",
                    "首轮梯度中，经 H4 的部分由 H4 对首轮参数的向量雅可比积获得，"
                    "总梯度减去此项即经直接共享 K/V 的部分。未执行的第二轮 K/V 权重梯度留空。",
                    "这是终步的离线探针。gradient_anchor8 对照原报告固定前 8 篇，"
                    "先前各检查点仍只有原 8 篇数据。"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--part", choices=MODELS, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--threads", type=int, default=4, help="CPU workers for PyTorch")
    for arg in ("weights", "data", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu for an explicit CPU run.")
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    progress(0, "核对验证流哈希及 256 个故事 ID")
    variants = MODELS[args.part]
    base = {r["variant"]: r for r in readref("experiments")}
    ids, tokens = heldout(args.data, base["yoco"], device)
    if args.part == "p02":
        starts, lengths = start_windows(args.data, ids, tokens)
    interventions = readref("interventions")
    far_ref = readref("layers") if args.part == "p02" else []
    grad_ref = readref("gradients") if args.part == "p03" else []
    draws = resamples(ids) if args.part == "p02" else None
    models, tables = {}, {}
    for idx, variant in enumerate(variants):
        if (ROOT.parent / "STOP").exists():
            raise SystemExit(75)
        ref = [r for r in interventions if r["variant"] == variant and r["step"] == "5000"]
        if ids != [r["story"] for r in ref]:
            raise ValueError(f"{variant}: validation story IDs or order changed")
        model, checksum = load_model(args.weights, variant, base[variant], device)
        models[variant] = checksum

        def update(frac, task):
            if (ROOT.parent / "STOP").exists():
                raise SystemExit(75)
            progress(.98 * (idx+frac) / len(variants), f"{variant} · {task} · {frac:.0%}")

        if args.part == "p02":
            far = {(r["story"], int(r["layer"])): float(r["far"]) for r in far_ref
                   if r["variant"] == variant and r["step"] == "5000"}
            result = attention(model, tokens, ids, draws, ref, far, lambda x: update(.9*x, "注意力与逐层遮挡"))
            result.update(start_attention(model, starts, ids, lengths, draws, result["attention_by_story"],
                                          lambda x: update(.9+.1*x, "同故事真实开头对照")))
        else:
            measure_grad = variant in ("loop", "yoco", "replay")
            portion = .55 if measure_grad else 1.
            result = activations(model, tokens, ids, ref, lambda x: update(x*portion, "激活与谱"))
            if measure_grad:
                anchor = {(int(r["layer"]), r["group"]): r for r in grad_ref
                          if r["variant"] == variant and r["step"] == "5000"}
                result.update(gradients(model, tokens[:64], ids[:64], anchor,
                                        lambda x: update(portion + (1-portion)*x, "分轮梯度")))
        del model
        for key, rows in result.items():
            tables.setdefault(key, []).extend(rows)
    progress(.99, "保存明细与校验结果")
    for key, rows in tables.items():
        writecsv(args.out, key, rows)
    keep = ("attention", "attention_paired", "story_starts", "activations", "ranks", "gradients",
            "writer_gradients", "norm_parameters")
    summary = dict(part=args.part, seed=9, step=5000, precision="FP32", n_stories=N,
                   n_gradient_stories=64 if args.part == "p03" else None,
                   device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
                   device_type=device.type, torch_version=str(torch.__version__),
                   validation_sha256=base["yoco"]["validation_sha256"], checkpoint_sha256=models,
                   query_start=127, targets=Q, cutoff=CUT, files=[key+".csv" for key in tables],
                   **{k: tables[k] for k in keep if k in tables}, **explain(args.part, tables))
    if args.part == "p02":
        summary["start_control"] = dict(window="first 160 tokens, EOS excluded", input="0..158",
            targets="128..159", n_identical=sum(n==160 for n in lengths),
            n_overlapping_inputs=sum(n<319 for n in lengths), n_overlapping_targets=sum(n<192 for n in lengths))
        summary["definitions"].append("story_starts 使用同 256 篇故事各自最前 160 个 token，按原哈希顺序配对。"
            "首位为流中故事的开头，不保证是 BOS。查询仍在窗口第 127 至 158 位（从零计），"
            "上下文、原文位置和对应预测目标随窗口改变。起始窗口减末尾窗口的差值仅作描述。")
    tmp = args.out / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, args.out / "summary.json")
    progress(1., summary["headline"])


if __name__ == "__main__":
    main()
