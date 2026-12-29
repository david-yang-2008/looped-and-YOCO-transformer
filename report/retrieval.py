"""A9: last-call token retrieval on the original 256 T windows. No training."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from probes_extra import SUP, Q, LM, digest, load, logits, reference, writecsv

WINDOW_HASH = "4247ff81b53303cd8ab3e88ed603ce7f60bcfac94310fb5e93f5ae576e1421f9"
LUCY = (128, 136)  # T129, target position in the suffix, zero-based


def windows(folder):
    ref, = reference("experiments", "yoco")
    path = folder / "validation.bin"
    tok = SUP / "DLOPT9/training/tokenizer.json"
    if digest(path) != ref["validation_sha256"] or digest(tok) != ref["tokenizer_sha256"]:
        raise ValueError("Unexpected validation stream or tokenizer")
    data = np.fromfile(path, dtype="<u2")
    eos = np.flatnonzero(data == 2)
    begin, end = eos[:-1]+1, eos[1:]
    eligible = end[(begin >= len(data)*3//4) & (end-begin >= 160)]
    offsets = np.random.default_rng(202612193).permutation(eligible)[:256]
    ids = np.stack([data[j-160:j] for j in offsets])
    if hashlib.sha256(ids.tobytes()).hexdigest() != WINDOW_HASH:
        raise ValueError("Historical T windows not reproduced")
    lucy = json.loads(tok.read_text("utf-8"))["model"]["vocab"]["▁Lucy"]
    if lucy != 28846 or np.flatnonzero(ids[LUCY[0]] == lucy).tolist() != [31, 55, 136]:
        raise ValueError("Lucy identity or positions differ")
    return torch.from_numpy(ids.astype(np.int64)), offsets.tolist()


def matches(x):
    # y is target position. Query y-1 can see keys 0..y-1, inclusive.
    y = torch.arange(128, 160, device=x.device)[:, None]
    col = torch.arange(159, device=x.device)
    dist = y - col
    same = (dist > 0) & (x[:, -Q:, None] == x[:, None, :-1])
    kind = same[:, :, :96].any(2).long() + 2*same[:, :, 96:].any(2).long()
    old = (same * col).amax(2)
    lag = y.T - old
    candidates = (~same) & (dist > 0) & ((dist-1)//32 == (lag[:, :, None]-1)//32)
    keep = same.any(2) & (lag >= 65) & (lag <= 128) & candidates.any(2)
    ctrl = (col - old[:, :, None]).abs().masked_fill(~candidates, 999).argmin(2)
    return kind, keep, old, ctrl


@torch.no_grad()
def measure(model, tokens):
    # Only L8 is changed. Its attention output, FFN and LM head are positionwise.
    m = model.backbone.layers[3]
    norm = m.norm2 if model.backbone.second_norms is None else model.backbone.second_norms[3][1]
    native = "DD" if model.kv_groups == 4 else "NN"
    routes = list(dict.fromkeys([native, "DD", "AD", "DA", "AA", "CD", "DC", "CC"]))
    col = torch.arange(159, device=tokens.device)
    future = col > col[-Q:, None]
    prefix, found = [], []
    for start in range(0, len(tokens), 8):
        b, cap = tokens[start:start+8], []
        z, _ = logits(model, b[:, :-1], capture=cap)
        kind, keep, old, ctrl = matches(b)
        bank = dict(zip("ABCDN", [c[2:] for c in cap[:4]] + [cap[7][2:]]))
        h, q = cap[6][0][:, -Q:], cap[7][1][:, :, -Q:]

        def ce(out):
            return F.cross_entropy(out.flatten(0, 1), b[:, -Q:].flatten(), reduction="none").view(len(b), Q)

        for route in routes:
            k, v = bank[route[0]][0], bank[route[1]][1]
            scores = (q @ k.transpose(-1, -2) / math.sqrt(q.size(-1))).masked_fill(future, -torch.inf)

            def loss(block):
                p = scores.masked_fill(block, -torch.inf).softmax(-1)
                u = h + m.wo((p @ v).transpose(1, 2).reshape_as(h))
                a = norm(u)
                out = u + m.down(F.silu(m.gate(a)) * m.up(a))
                return ce(F.linear(model.norm(out), model.embed.weight)), p.mean(1)

            base, mass = loss(future)
            if route == native:
                torch.testing.assert_close(base, ce(z), rtol=1e-4, atol=1e-4)
                hidden = loss(col < 96)[0]
                ref, _ = logits(model, b[:, :-1], blocks={8: 96})
                torch.testing.assert_close(hidden, ce(ref), rtol=1e-4, atol=1e-4)
                for i, row in enumerate((hidden-base).tolist()):
                    for j, delta in enumerate(row):
                        prefix.append(dict(story=start+i, target=128+j, token=int(b[i, 128+j]),
                                           kind=int(kind[i, j]), delta_ce=delta))
            a, c = [loss((col == x[:, None, :, None]) & keep[:, None, :, None])[0]-base
                    for x in (old, ctrl)]
            att = mass.gather(2, old.unsqueeze(2)).squeeze(2)
            for (i, j), vals in zip(keep.nonzero().tolist(), torch.stack([base, a, c, att], 2)[keep].tolist()):
                found.append(dict(story=start+i, target=128+j, token=int(b[i, 128+j]), route=route,
                                  old=int(old[i, j]), control=int(ctrl[i, j]), base=vals[0], same=vals[1],
                                  ctrl=vals[2], mass=vals[3], probability=math.exp(-vals[0])))
    return prefix, found, routes


def summary(prefix, found, routes, n):
    draws = np.random.default_rng(2026121904).integers(0, n, (10000, n))
    rows = []

    def add(label, group, values):
        ids = [r["story"] for r in group]
        den = np.bincount(ids, minlength=n)[draws].sum(1)
        num = np.bincount(ids, weights=values, minlength=n)[draws].sum(1)
        lo, hi = np.quantile(num[den > 0]/den[den > 0], [.025, .975])
        rows.append(dict(metric=label, tokens=len(ids), stories=len(set(ids)),
                         mean=float(np.mean(values)), lo95=lo, hi95=hi))

    for kind, label in enumerate(("first", "prefix_only", "recent_only", "both")):
        group = [r for r in prefix if r["kind"] == kind]
        if group:
            add("prefix_" + label, group, [r["delta_ce"] for r in group])
    for route in routes:
        group = [r for r in found if r["route"] == route]
        diff = np.array([r["same"]-r["ctrl"] for r in group])
        add(route+"_same_minus_control", group, diff)
        if route == routes[0]:
            anchor = diff
        else:
            add(route+"_change_from_native", group, diff-anchor)
    return rows


def self_test():
    torch.manual_seed(966)
    tokens = torch.randint(0, 64, (8, 160))
    tokens[0, :136] = 1
    tokens[0, 55] = tokens[0, 136] = 7
    for name in ("yoco", "replay", "loop_norm", "loop"):
        model = LM(name, dim=16, heads=2, ffn=32, vocab=64).eval().requires_grad_(False)
        prefix, found, routes = measure(model, tokens)
        case = next(r for r in found if r["story"] == 0 and r["target"] == 136)
        assert case["old"] == 55 and case["control"] == 54 and prefix[8]["kind"] == 1
        assert len(summary(prefix, found, routes, len(tokens))) >= 15
    print("PASS: synthetic self-test only. No trained-model results written.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--check-data", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for arg in ("checkpoint", "data", "out"):
        p.add_argument("--" + arg, type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    if args.self_test:
        return self_test()
    if not args.data or not (args.check_data or (args.checkpoint and args.out)):
        p.error("provide --checkpoint, --data, --out or use --check-data --data DIR")
    tokens, offsets = windows(args.data)
    kind, keep, old, ctrl = matches(tokens)
    if int(keep.sum()) != 893 or not keep[128, 8] or int(old[128, 8]) != 55:
        raise ValueError("Historical retrieval sample not reproduced")
    print("T windows verified. Group sizes:", kind.flatten().bincount().tolist())
    print("Matched targets:", int(keep.sum()), "Lucy T129: old=55, target=136, control=", int(ctrl[128, 8]))
    if args.check_data:
        return
    model, ref, seed, checksum = load(args.checkpoint, args.device)
    if model.variant == "std8":
        p.error("Use loop_norm, loop, yoco or replay")
    dest = args.out / f"retrieval_{model.variant}_s{seed}"
    if dest.exists():
        p.error(f"{dest} already exists, choose a fresh output path")
    prefix, found, routes = measure(model, tokens.to(args.device))
    lucy = [r for r in found if (r["story"], r["target"]) == LUCY]
    stats = summary(prefix, found, routes, len(tokens))
    dest.mkdir(parents=True)
    for file, rows in (("prefix", prefix), ("retrieval", found), ("lucy", lucy), ("summary", stats)):
        writecsv(dest, file, [dict(r, variant=model.variant, seed=seed) for r in rows])
    meta = dict(variant=model.variant, seed=seed, step=5000, precision="FP32", torch=str(torch.__version__),
                device=args.device, checkpoint_sha256=checksum, validation_sha256=ref["validation_sha256"],
                native=routes[0], window_sha256=WINDOW_HASH, eos_offsets=offsets)
    (dest / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {dest}")


if __name__ == "__main__":
    main()
