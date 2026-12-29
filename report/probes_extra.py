"""Additional frozen-weight probes for DLOPT 9. Run from the repository root."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

EXP = Path(__file__).resolve().parents[1] / "experiments"
SUP = EXP / "kv_supplement"
REF = EXP / "kv_reuse_5000"
sys.path.insert(0, str(SUP))
from probes_ext import (Q, Spectrum, boot, check_error, heldout, logits,
                        resamples, source_index, writecsv)
from net import LM
from probes import _ce, _gradients
from train import digest


def reference(table, variant):
    with (REF / "seed9" / f"{table}.csv").open(encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f)
                if r["variant"] == variant and r.get("step", "5000") == "5000"]


def load(path, device):
    """Only accept the listed full checkpoints or the corresponding P1 exports."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = state["config"]
    name, seed = cfg["variant"], cfg["seed"]
    if (name not in ("loop_norm", "loop", "replay", "yoco", "std8") or seed not in (9, 19, 29)
            or (name == "std8" and seed != 9)):
        raise ValueError("Unsupported variant or seed")
    ref, = reference("experiments", name)
    if state["step"] != 5000 or any(cfg[k] != ref[k] for k in
                                      ("train_sha256", "validation_sha256", "tokenizer_sha256")):
        raise ValueError("Expected the original corpus and step 5000")
    if seed == 9:
        file = REF / "probes/representations/config.json"
        accepted = {json.loads(file.read_text("utf-8-sig"))["checkpoint_sha256"][name]}
    else:
        file = SUP / "terminal_models/manifest.json"
        entry = json.loads(file.read_text("utf-8-sig"))[f"P1-{name}_s{seed}.pt"]
        accepted = {entry["sha256"], entry["source_sha256"]}
    checksum = digest(path)
    if checksum not in accepted:
        raise ValueError(f"Checkpoint digest differs from {file}")
    model = LM(name)
    model.load_state_dict(state["model"])
    return model.eval().requires_grad_(False).to(device), ref, seed, checksum


def replace(model, x, call, kv):
    """Override only the second use of one physical layer. Keep all later calls live."""
    visits = 0

    def hook(layer, args, kwargs):
        nonlocal visits
        visits += 1
        if visits == 2:
            kwargs["shared"] = kv
        return args, kwargs

    handle = model.backbone.layers[call - 5].register_forward_pre_hook(hook, with_kwargs=True)
    try:
        out, _ = logits(model, x)
    finally:
        handle.remove()
    if visits != 2:
        raise RuntimeError("Unexpected layer schedule")
    return out


@torch.no_grad()
def forward_probes(model, tokens, stories):
    spectra = [Spectrum(model.dim, tokens.device) for _ in range(8)]
    by_story, values, controls = [], {}, []
    for start in range(0, len(tokens), 8):
        batch = tokens[start:start+8]
        x, cap = batch[:, :-1], []
        z, _ = logits(model, x, capture=cap)
        base = _ce(z, batch, Q)
        controls.extend(base.tolist())
        for acc, (h, _, _, _) in zip(spectra, cap):
            acc.add(h)
        if model.variant == "std8":
            continue
        for call in range(5, 9):
            h, q, k, v = cap[call-1]
            if start == 0:
                torch.testing.assert_close(replace(model, x, call, (k, v)), z,
                                           rtol=2e-5, atol=2e-5)
            # Replay and YOCO alternatives. Call 8 has only one distinct donor.
            for source in sorted({call-4, 4}):
                h1, q1, a, b = cap[source-1]
                cos = [F.cosine_similarity(u[:, :, -Q:], w[:, :, -Q:], dim=-1).mean((1, 2))
                       for u, w in ((k, a), (v, b), (q, q1))]
                cos.append(F.cosine_similarity(h[:, -Q:], h1[:, -Q:], dim=-1).mean(1))
                for part, kv in (("K", (a, v)), ("V", (k, b)), ("KV", (a, b))):
                    delta = _ce(replace(model, x, call, kv), batch, Q) - base
                    native = source_index(model, call)
                    if source == native:
                        torch.testing.assert_close(delta, torch.zeros_like(delta), rtol=0, atol=2e-5)
                    key = (call, native, source, part)
                    values.setdefault(key, []).extend(delta.tolist())
                    for sid, row in zip(stories[start:start+8], torch.stack([base, delta, *cos], 1).tolist()):
                        by_story.append(dict(story=sid, call=call, native=native, source=source,
                                             part=part, ce=row[0], delta_ce=row[1], k_cos=row[2],
                                             v_cos=row[3], q_cos=row[4], h_cos=row[5]))
    ranks = [acc.summary(model.variant, f"H{i}")[0] for i, acc in enumerate(spectra, 1)]
    results = {"ranks": ranks}
    if by_story:
        draws, paired = resamples(stories), []
        for (call, native, source, part), diffs in values.items():
            lo, hi = boot(np.asarray(diffs), draws)
            paired.append(dict(call=call, native=native, source=source, part=part, n=len(diffs),
                               delta_ce=float(np.mean(diffs)), lo95=lo, hi95=hi))
        contrasts = []
        for call in range(5, 8):
            native = source_index(model, call)
            for part in ("K", "V", "KV"):
                d = np.subtract(values[call, native, call-4, part], values[call, native, 4, part])
                lo, hi = boot(d, draws)
                contrasts.append(dict(call=call, part=part, n=len(d), corresponding_minus_D=float(d.mean()),
                                      lo95=lo, hi95=hi))
        results.update(swaps_by_story=by_story, swaps=paired, contrasts=contrasts)
    return results, controls


def run(model, tokens, stories, seed):
    tables, controls = forward_probes(model, tokens, stories)
    if seed == 9:
        ref = reference("interventions", model.variant)
        if stories != [r["story"] for r in ref]:
            raise ValueError("Held-out story IDs or order differ from the archive")
        check_error("Baseline CE", controls, [float(r["ce128"]) for r in ref])
    if model.variant != "std8":
        tables["gradients"] = _gradients(model, tokens[:64], Q)
        if seed == 9:
            anchor = _gradients(model, tokens[:8], Q)
            ref = {(int(r["layer"]), r["group"]): r for r in reference("gradients", model.variant)}
            for row in anchor:
                old = ref[row["layer"], row["group"]]
                for k in ("norm_first", "norm_second", "cosine"):
                    np.testing.assert_allclose(row[k], float(old[k]), rtol=2e-3, atol=2e-4)
            tables["anchor8"] = anchor
        model.requires_grad_(False)
    return tables


def self_test():
    torch.manual_seed(966)
    tokens = torch.randint(0, 64, (8, 160))
    for name in ("loop_norm", "loop", "replay", "yoco", "std8"):
        model = LM(name, dim=16, heads=2, ffn=32, vocab=64).eval().requires_grad_(False)
        rows = run(model, tokens, list(map(str, range(8))), None)
        assert len(rows["ranks"]) == 8 and all(1 <= r["effective_rank"] <= 16 for r in rows["ranks"])
        if name != "std8":
            assert len(rows["gradients"]) == 15 and len(rows["swaps_by_story"]) == 8*21
            assert len(rows["contrasts"]) == 9 and any(abs(r["delta_ce"]) > 1e-5 for r in rows["swaps"])
    print("PASS: synthetic CPU self-test only. No trained-model results written.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for arg in ("checkpoint", "data", "out"):
        p.add_argument("--" + arg, type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    if args.self_test:
        return self_test()
    if not (args.checkpoint and args.data and args.out):
        p.error("provide --checkpoint, --data, --out or run --self-test")
    model, ref, seed, checksum = load(args.checkpoint, args.device)
    stories, tokens = heldout(args.data, ref, args.device)
    dest = args.out / f"{model.variant}_s{seed}"
    if dest.exists():
        p.error(f"{dest} already exists, choose a fresh output path")
    tables = run(model, tokens, stories, seed)
    dest.mkdir(parents=True)
    for name, rows in tables.items():
        writecsv(dest, name, [dict(row, variant=model.variant, seed=seed) for row in rows])
    meta = dict(variant=model.variant, seed=seed, step=5000, precision="FP32", torch=str(torch.__version__),
                device=args.device, checkpoint_sha256=checksum, validation_sha256=ref["validation_sha256"],
                stories=stories, gradient_stories=0 if model.variant == "std8" else 64)
    (dest / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {dest}")


if __name__ == "__main__":
    main()
