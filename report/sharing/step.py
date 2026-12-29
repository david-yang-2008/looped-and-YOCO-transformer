"""Finite, norm-matched local changes on the independent 1,000-step checkpoints.
Only anonymous per-batch scalars are saved. No checkpoint is written or updated.
"""
import argparse
import copy
import csv
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/kv_supplement"))
from probes_ext import LM, _ce, _examples, digest
sys.path.insert(0, str(ROOT / "report/stage"))
from reroute import HASH, VAL

FRONT = {i: 96 for i in range(1, 5)}
BACK = {i: 96 for i in range(5, 9)}
RADII = (0.004, 0.008)


def score(model, split, tokens, blocks=None):
    h = model.backbone(model.embed(tokens[:, :-1]), split=split, blocks=blocks)
    z = F.linear(model.norm(h[:, -32:]), model.embed.weight)
    return _ce(z, tokens, 32).mean()


def measure(model, split, tokens, goal):
    if goal == "ce":
        return score(model, split, tokens)
    # Increase the signed late-minus-early contrast, not its magnitude.
    return score(model, split, tokens, BACK) - score(model, split, tokens, FRONT)


def probe(model, split, tokens, goal, verify):
    weights = [m.wo.weight.requires_grad_(True)
               for layers in (model.backbone.layers, split) for m in layers]
    old = torch.stack([m.detach() for m in weights])
    assert torch.equal(old[:4], old[4:])
    start = measure(model, split, tokens, goal)
    grad = torch.stack(torch.autograd.grad(start, weights))
    if verify:
        tied = measure(model, None, tokens, goal)
        torch.testing.assert_close(start, tied, rtol=0, atol=1e-6)
        actual = torch.stack(torch.autograd.grad(tied, weights[:4]))
        torch.testing.assert_close(actual, grad[:4] + grad[4:], rtol=1e-4, atol=1e-6)
    # Project onto equal changes, then normalize in the same 8-call space.
    proj = ((grad[:4] + grad[4:]) / 2).repeat(2, 1, 1)
    direction = -1 if goal == "ce" else 1
    rows = []
    with torch.no_grad():
        for name, g in (("tied", proj), ("free", grad)):
            slope = g.double().norm().item()
            unit = g * (direction / slope)
            for eps in RADII:
                new = old + eps * unit
                length = (new - old).double().norm().item()
                if abs(length - eps) > eps * 0.0001:
                    raise ValueError("Incorrect step length")
                for w, v in zip(weights, new):
                    w.copy_(v)
                end = measure(model, split, tokens, goal)
                if verify and name == "tied":
                    torch.testing.assert_close(end, measure(model, None, tokens, goal),
                                               atol=1e-6, rtol=0)
                rows.append(dict(goal=goal, rule=name, eps=eps, norm=length,
                                 start=start.item(), end=end.item(), slope=slope,
                                 gain=direction * (end-start).item()))
        for w, v in zip(weights, old):
            w.copy_(v)
        assert torch.equal(torch.stack(weights), old)
    return rows


def run(args):
    if digest(args.validation) != VAL:
        raise ValueError("Unexpected validation stream")
    names, x, kind, _ = _examples(np.memmap(args.validation, mode="r", dtype="<u2"), 512)
    assert kind == "heldout_stories" and len(set(names)) == 512
    tokens = torch.from_numpy(x[256:320])
    path = args.weights / (args.model + "_best.pt")
    if digest(path) != HASH[args.model]:
        raise ValueError("Unexpected checkpoint")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert state["step"] == 1000 and state["config"]["seed"] == 9
    with torch.device("meta"):
        model = LM(args.model)
    model.load_state_dict(state["model"], assign=True)
    model.eval().requires_grad_(False)
    split = copy.deepcopy(model.backbone.layers)
    t = time.monotonic()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as f:
        w = None
        for i in range(0, len(tokens), 4):
            for goal in ("ce", "gap"):
                for row in probe(model, split, tokens[i:i+4], goal, i == 0):
                    values = dict(model=args.model, batch=i // 4 + 1, **row)
                    if w is None:
                        w = csv.DictWriter(f, fieldnames=values, lineterminator="\n")
                        w.writeheader()
                    w.writerow(values)
            f.flush()
            print(args.model, i+4, round(time.monotonic()-t, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--model", choices=["loop", "yoco"], default="loop")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    run(args)
