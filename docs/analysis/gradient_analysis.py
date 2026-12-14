"""Frozen checkpoint. Differentiate per-story mean CE wrt residual activations.

Example: python gradient_analysis.py --package CPU分享包 --mode loop --data val.json --out result
Requires PyTorch and tokenizers. Input is TinyStories validation first-rows JSON.
For YOCO, D's K,V branch off from H3 and are read directly by every second-round
attention layer. This bypasses H4..H7. Their context-only positions have zero
gradients by construction. This does not mean the model ignores earlier context.
"""
import argparse
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import torch
import torch.nn.functional as F
import tokenizers
from tokenizers import Tokenizer

SEG = {"far": (0, 96), "near": (96, 127), "query": (127, 159)}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def select(path, tok):
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["split"] == "validation"
    samples = {}
    for r in data["rows"]:
        assert not r.get("truncated_cells")
        text = r["row"]["text"]
        ids = tok.encode(text, add_special_tokens=False).ids
        if len(ids) >= 160:
            sid = hashlib.sha256(text.encode()).hexdigest()
            samples.setdefault(sid, (len(ids), ids[-160:]))
    return list(samples.items()), len(data["rows"])


def probe(net, batch):
    ids = torch.tensor([item[1][1] for item in batch], dtype=torch.long)
    # The unbatched L_i is averaged over 32 tokens. Summing L_i (no cross-story
    # computation) avoids a batch-size-dependent gradient scaling factor.
    states = [net.embed(ids[:, :-1]).detach().requires_grad_()]
    # Register once per physical layer. A repeated module appends two outputs in
    # execution order, so states indexes calls, not physical layers.
    hooks = [mod.register_forward_hook(lambda mod, inputs, out: states.append(out[0]))
             for mod in net.backbone.layers]
    try:
        h8 = net.backbone(states[0])
    finally:
        for hook in hooks:
            hook.remove()
    assert len(states) == 9 and h8 is states[-1]
    logits = F.linear(net.norm(h8[:, -32:]), net.embed.weight)
    loss = F.cross_entropy(logits.flatten(0, 1), ids[:, -32:].reshape(-1),
                           reduction="none").view(-1, 32).mean(1)
    gradients = torch.autograd.grad(loss.sum(), states)
    assert torch.isfinite(loss).all() and not gradients[-1][:, :127].count_nonzero()
    if net.mode == "yoco":
        # With fully shared KV the second-round hidden stream mixes no positions:
        # all cross-position information comes through the separate KV branch.
        assert all(not g[:, :127].count_nonzero() for g in gradients[4:])
    squares = torch.stack([g.double().square().sum(-1) for g in gradients], dim=1)
    total = squares.sum(-1)
    assert torch.isfinite(total).all() and (total > 0).all()
    parts = {s: squares[..., a:b].sum(-1) for s, (a, b) in SEG.items()}
    torch.testing.assert_close(sum(parts.values()), total)
    rows = []
    for i, (sid, (n, _)) in enumerate(batch):
        for j in range(9):
            g = total[i,j].item()
            row = dict(story=sid, n_tokens=n, layer=j, ce=loss[i].item(),
                       grad_fro=g**0.5, rel_to_h8=(g/total[i,8].item())**0.5)
            for seg, (a,b) in SEG.items():
                energy = parts[seg][i,j].item()
                row[seg + "_share"] = energy/g
                row[seg + "_mean_sq"] = energy/(b-a)
            row["far_of_context"] = (row["far_share"]/(row["far_share"]+row["near_share"])
                                     if j < 8 and row["far_share"]+row["near_share"]>0 else None)
            rows.append(row)
    return rows


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--mode", choices=("standard","loop","yoco"),
                    help="Model to load, defaults to checkpoint config or standard")
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--interventions", type=Path,
                    help="Optional interventions.csv to verify per-story ce128 values")
    args = ap.parse_args()
    assert args.batch_size > 0
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(9)
    sys.path.insert(0, str(args.package.resolve()))
    from models import build_model
    pt = args.checkpoint or args.package / f"{args.mode or 'standard'}_best.pt"
    tp = args.package / "tokenizer.json"
    state = torch.load(pt, map_location="cpu", weights_only=True)
    cfg = state["config"]
    mode = cfg["mode"]
    assert mode in ("standard","loop","yoco") and (args.mode is None or args.mode == mode)
    assert cfg["tokenizer_sha256"] == digest(tp)
    net = build_model(mode, cfg["ffn_dim"])
    net.load_state_dict(state["model"], strict=True)
    net.eval().requires_grad_(False)
    step = state.get("step")
    del state
    samples,count = select(args.data, Tokenizer.from_file(str(tp)))
    rows = []
    print(mode, "checkpoint step", step, "eligible stories", len(samples), flush=True)
    for start in range(0, len(samples), args.batch_size):
        rows.extend(probe(net, samples[start:start+args.batch_size]))
        print(len(rows)//9, "evaluated", flush=True)
    stats = []
    for j in range(9):
        subset = [r for r in rows if r["layer"] == j]
        d = dict(layer=j, n=len(subset))
        for key in list(subset[0])[3:]:
            col = [r[key] for r in subset if r[key] is not None]
            d[key+"_mean"] = statistics.mean(col) if col else None
            d[key+"_median"] = statistics.median(col) if col else None
        stats.append(d)
        print(j, d["grad_fro_mean"], d["rel_to_h8_mean"], d["far_share_mean"],
              d["near_share_mean"], d["query_share_mean"])
    check = None
    if args.interventions:
        with args.interventions.open(encoding="utf-8-sig", newline="") as f:
            ref = list(csv.DictReader(f))
        ce = {r["story"]:float(r["ce128"]) for r in ref}
        assert len(ce) == len(ref) == len(samples)
        assert ce.keys() == {sid for sid,_ in samples}
        err = max(abs(r["ce"] - ce[r["story"]]) for r in rows)
        check = {"stories":len(ce), "max_abs_delta":err, "tolerance":1e-5,
                 "interventions_sha256":digest(args.interventions)}
        print("ce128 cross-check:", check)
        assert err <= check["tolerance"]
    args.out.mkdir(exist_ok=True, parents=True)
    save(args.out/"gradient_by_story.csv", rows)
    save(args.out/"gradient_by_depth.csv", stats)
    report = {
        "mode":mode, "ce128_cross_check":check,
        "step":step, "checkpoint_sha256":digest(pt), "tokenizer_sha256": digest(tp),
        "data_sha256":digest(args.data), "batch_size":args.batch_size, "threads":2,
        "torch":str(torch.__version__), "tokenizers":tokenizers.__version__, "dtype":"float32",
        "preview_rows":count, "eligible_distinct_stories":len(samples),
        "segments_zero_based_half_open": SEG,
        "definitions": {
            "sample":"Unchanged UTF-8 story text SHA256. No special tokens. Last 160 tokens per eligible distinct validation story.",
            "ce":"Mean natural-log cross-entropy over 32 teacher-forced predictions from input[127:159] to target sequence[128:160].",
            "layer":"0 = embedding lookup output. 1..8 = successive block call outputs before next layer or final norm. Parameters frozen.",
            "yoco_bypass":"In YOCO, first-round D forms K,V from H3, bypassing H4 onward. Gradients at H4..H7 miss the direct KV path. Zero context gradient there does not imply zero context use.",
            "grad_fro":"Frobenius norm of per-story CE gradient wrt the 159 x 512 residual states at this depth.",
            "rel_to_h8":"grad_fro divided by same story's grad_fro at H8.",
            "*_share":"Segment sum of squared gradients divided by whole 159-position sum, within one story and layer.",
            "*_mean_sq":"Segment sum of squared gradients divided by its number of positions (96, 31 or 32).",
            "far_of_context":"Far share among the first 127 context-only positions. Null where the denominator is zero, including H8 in all modes and H4..H7 in YOCO.",
            "aggregate":"Mean and median across stories. Segments differ in length. Quantifies local sensitivity at fixed weights, not causal importance or training dynamics."
        },
        "stats":stats}
    (args.out/"gradient_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
