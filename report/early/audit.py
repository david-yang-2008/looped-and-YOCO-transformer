"""Read-only final-32-query masking audit on three separate 1,000-step models."""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HASHES = dict(
    yoco="a9d21f2311e5db0dc5d736e04f113c22354d4e99ad9552cb6b6fbc9671a356ca",
    loop="ea28f3079ba1dbf87d809f8564cd8319d8d2457d6aa9db6d223161573ab55925",
    std8="cf4564b51b45bce052da2bc06e694735ebfcd24f8243550f1a33c9c5278c615b")
VALID = "c43b5c3080e7ba19677661d0d94cfee205f859be1af9397768293dedd8174395"
TOKENIZER = "bcd04f0eadf90287bd26e1a183ac487d8a141b09b06aecb7725bbdd343640f2e"


def dataset(path, repo):
    if digest(path) != VALID:
        raise ValueError("Unexpected validation corpus")
    ids, windows, kind, offset = _examples(np.memmap(path, mode="r", dtype="<u2"), 512)
    with (repo / "experiments/kv_reuse_5000/seed9/interventions.csv").open(encoding="utf-8-sig") as f:
        expected = [r["story"] for r in csv.DictReader(f) if r["variant"] == "yoco"]
    assert ids[:256] == expected and kind == "heldout_stories" and offset == START
    assert len(set(ids)) == 512 and len(set(row.tobytes() for row in windows)) == 512
    return torch.from_numpy(windows)


def model_from(root, variant):
    mode = "standard" if variant == "std8" else variant
    path = root / f"{mode}_best.pt"
    if digest(path) != HASHES[variant]:
        raise ValueError(f"Unexpected file for {variant}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = state["config"]
    assert state["step"] == 1000 and cfg["seed"] == 9 and cfg["mode"] == mode
    assert cfg["validation_sha256"] == VALID and cfg["tokenizer_sha256"] == TOKENIZER
    model = LM(variant)
    model.load_state_dict(state["model"], strict=True)
    return model.eval().requires_grad_(False)


def masked(model, b, cap, first, length):
    # The mask never touches the earlier 127 queries. Reuse that prefix only.
    backbone = model.backbone
    h = model.embed(b[:, 127:159]) if first else cap[3][0][:, -32:]
    d = model.dim // model.heads
    angle = torch.arange(127, 159)[:, None] * (10000. ** (-torch.arange(0, d, 2).float() / d))
    angles = angle.cos(), angle.sin()
    kv_d = cap[3][2:]
    for i in range(0 if first else 4, 8):
        layer = backbone.layers[i % len(backbone.layers)]
        norms = backbone.second_norms[i-4] if i >= 4 and backbone.second_norms is not None else None
        shared = kv_d if i >= backbone.kv_groups else None
        past = None if shared else tuple(t[:, :, :127] for t in cap[i][2:])
        h, _, k, v = layer(h, angles, past=past, shared=shared, norms=norms,
                           local=False, cutoff=length if (i < 4) == first else 0)
        if i == 3:
            kv_d = k, v
    return F.linear(model.norm(h), model.embed.weight)


@torch.inference_mode()
def evaluate(model, data, lengths, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with dest.with_suffix(".part").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "cut", "ce", "first4", "last4"])
        for idx in range(0, len(data), 8):
            b = data[idx:idx+8]
            cap = []
            z, _ = logits(model, b[:, :-1], capture=cap)
            base = _ce(z, b, 32)
            for length in lengths:
                deltas = []
                for first in (True, False):
                    out = masked(model, b, cap, first, length)
                    if idx == 0:
                        cuts = {j: length for j in range(1,9) if (j <= 4) == first}
                        ref, _ = logits(model, b[:1, :-1], blocks=cuts)
                        error = float((out[:1]-ref).abs().max())
                        print(dest.stem, length, "first" if first else "last", "max_err", error, flush=True)
                        torch.testing.assert_close(out[:1], ref, rtol=1e-4, atol=1e-4)
                    deltas.append(_ce(out, b, 32)-base)
                for j, row in enumerate(torch.stack([base]+deltas, dim=-1).tolist()):
                    writer.writerow([idx+j, length, *(f"{v:.9f}" for v in row)])
            f.flush()
            if (idx+8) % 32 == 0:
                print(dest.stem, idx+8, round(time.monotonic()-start, 1), flush=True)
    dest.with_suffix(".part").replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", nargs="+", choices=list(HASHES), default=list(HASHES))
    p.add_argument("--sets", nargs="+", default=["new"],
                   choices=["new", "original", "sensitivity"])
    args = p.parse_args()
    sys.path.insert(0, str(args.repo / "experiments/kv_supplement"))
    from probes_ext import logits, LM, digest
    from probes import _ce, _examples, START
    torch.set_num_threads(3 if args.sets==["sensitivity"] else 4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    data = dataset(args.validation, args.repo)
    for key in args.models:
        model = model_from(args.weights, key)
        for split in args.sets:
            dest = args.out / f"{split}_{key}.csv"
            if dest.exists():
                raise FileExistsError(dest)
            evaluate(model, data[:256] if split=="original" else data[256:320] if split=="sensitivity" else data[256:],
                     (64,112) if split=="sensitivity" else (96,), dest)
