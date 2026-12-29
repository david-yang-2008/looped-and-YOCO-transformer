"""Track the actual masked contrast AFTER one CE descent step on the Loop checkpoint."""
import argparse
import copy
import csv
import time
from pathlib import Path

from step import (torch, np, digest, HASH, VAL, LM, _examples, measure)


def run(args):
    weight = args.weights / "loop_best.pt"
    if digest(weight) != HASH["loop"] or digest(args.validation) != VAL:
        raise ValueError("Unexpected checkpoint or corpus")
    state = torch.load(weight, map_location="cpu", weights_only=True, mmap=True)
    assert state["step"] == 1000 and state["config"]["seed"] == 9
    with torch.device("meta"):
        model = LM("loop")
    model.load_state_dict(state["model"], assign=True)
    model.eval().requires_grad_(False)
    split = copy.deepcopy(model.backbone.layers)
    ids, x, kind, _ = _examples(np.memmap(args.validation, mode="r", dtype="<u2"), 512)
    assert kind == "heldout_stories" and len(set(ids)) == 512
    tokens = torch.from_numpy(x[256:320])
    w = [m.wo.weight.requires_grad_(True) for layers in (model.backbone.layers, split)
         for m in layers]
    old = torch.stack([m.detach() for m in w])
    t = time.monotonic()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["batch", "rule", "eps", "ce_before", "ce_after",
                         "gap_before", "gap_after", "gap_change"])
        for j in range(16):
            batch = tokens[4*j:4*j+4]
            ce = measure(model, split, batch, "ce")
            g = torch.stack(torch.autograd.grad(ce, w))
            proj = ((g[:4] + g[4:]) / 2).repeat(2, 1, 1)
            with torch.no_grad():
                start = measure(model, split, batch, "gap").item()
                for rule, direction in (("tied", proj), ("free", g)):
                    unit = direction * (-1 / direction.double().norm().item())
                    for m, v in zip(w, old + 0.008 * unit):
                        m.copy_(v)
                    end = measure(model, split, batch, "gap").item()
                    after = measure(model, split, batch, "ce").item()
                    writer.writerow([j+1, rule, .008, ce.item(), after, start, end, end-start])
                for m, v in zip(w, old):
                    m.copy_(v)
                assert torch.equal(torch.stack(w), old)
            f.flush()
            print(j+1, round(time.monotonic()-t, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    run(a)
