"""BF16 inference only, using the seed-9 P0-4 weights and measurement schedule."""
import argparse
import gc
from pathlib import Path
import statistics as stats
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/kv_supplement"))
import benchmark_ext as bench  # noqa: E402

REFERENCE = ROOT / "experiments/kv_reuse_5000/benchmark/config.json"
FIELDS = tuple(k for k in bench.STATS if not k.startswith("train_"))
DTYPE = torch.bfloat16


@torch.inference_mode()
def measure(model, ids, prefill=bench.PREFILL, decode=bench.DECODE):
    # P0-4 inference() assumes four bytes per cached element. Here both the
    # parameters and the actual KV tensors must be BF16, not autocast FP32.
    model.eval()
    device, (batch, total) = ids.device, ids.shape
    if total != prefill + decode or any(p.dtype != DTYPE for p in model.parameters()):
        raise ValueError("Wrong sequence length or parameter dtype")
    cache = {}
    model(ids[:, :prefill], cache=cache)
    for i in range(prefill, prefill + min(8, decode)):
        model(ids[:, i:i + 1], cache=cache)
    del cache
    bench.sync(device)
    base = torch.cuda.memory_allocated(device) / 2**20 if device.type == "cuda" else 0.
    cache = {}
    bench.reset(device)
    start = time.perf_counter()
    model(ids[:, :prefill], cache=cache)
    bench.sync(device)
    prefill_ms = (time.perf_counter() - start) * 1000
    pre_peak = bench.peak(device)
    bench.reset(device)
    start = time.perf_counter()
    for i in range(prefill, total - 1):
        model(ids[:, i:i + 1], cache=cache)
    final = model(ids[:, -1:], cache=cache)
    bench.sync(device)
    seconds = time.perf_counter() - start
    dec_peak = bench.peak(device)

    shape = (batch, model.heads, total, model.dim // model.heads)
    if set(cache) != set(range(model.kv_groups)) or any(
            len(pair) != 2 or any(x.dtype != DTYPE or x.shape != shape for x in pair)
            for pair in cache.values()):
        raise ValueError("Wrong BF16 KV groups, shape or dtype")
    kv = sum(x.numel() * x.element_size() for pair in cache.values() for x in pair)
    if final.dtype != DTYPE or not torch.isfinite(final).all():
        raise ValueError("Invalid final logits")
    err = rms = match = None
    if batch == 1:  # Diagnostic outside the timed region. Report BF16 errors directly.
        ref = model(ids)[:, -1].float()
        diff = ref - final[:, -1].float()
        if not torch.isfinite(diff).all():
            raise ValueError("Nonfinite cache comparison")
        err, rms = diff.abs().max().item(), diff.square().mean().sqrt().item()
        match = int(ref.argmax(-1).item() == final[:, -1].argmax(-1).item())
    return dict(batch=batch, prefill_ms=prefill_ms, decode_tok_s=batch * decode / seconds,
                decode_ms_per_step=1000 * seconds / decode, peak_mib=max(pre_peak, dec_peak),
                prefill_peak_mib=pre_peak, decode_peak_mib=dec_peak, base_mib=base,
                decode_increment_mib=dec_peak - base, kv_mib=kv / 2**20,
                cache_max_err=err, cache_rmse=rms, cache_top1_match=match)


def summarize(rows):
    expected = [(r, p, m, b) for r, p, m, batches in bench.schedule() for b in batches]
    if [(x["round"], x["position"], x["model"], x["batch"]) for x in rows] != expected:
        raise ValueError("Missing or misordered benchmark rows")
    table, pairs = [], []
    for b in bench.BATCHES:
        groups = {m: [x for x in rows if x["batch"] == b and x["model"] == m] for m in bench.MODELS}
        for model, group in groups.items():
            row = dict(model=model, batch=b, rounds=len(group))
            for field in FIELDS:
                values = [x[field] for x in group]
                if not all(np.isfinite(v) and v > 0 for v in values):
                    raise ValueError(f"Invalid GPU measurement: {field}")
                row[field] = stats.median(values)
                row[field + "_mad"] = stats.median(abs(v - row[field]) for v in values)
            table.append(row)
        for left, right in bench.CONTRASTS:
            for field in ("prefill_ms", "decode_tok_s", "peak_mib", "decode_peak_mib", "kv_mib"):
                ratios = [x[field] / y[field] for x, y in zip(groups[left], groups[right])]
                pairs.append(dict(left=left, right=right, batch=b, metric=field,
                                  median_left_over_right=stats.median(ratios),
                                  left_greater=sum(q > 1 for q in ratios), rounds=len(ratios)))
    return table, pairs


def run(weights, validation, out):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability()[0] < 8 \
            or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expose exactly one CUDA GPU with native BF16 support")
    cfg = bench.read_json(REFERENCE)
    info = {k: cfg[k] for k in ("train_sha256", "validation_sha256", "tokenizer_sha256")}
    if bench.sha(validation) != info["validation_sha256"]:
        raise ValueError("validation.bin differs from P0-4")
    val = np.memmap(validation, mode="r", dtype="<u2")
    torch.set_num_threads(2)
    torch.manual_seed(9)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda", 0)
    prop = torch.cuda.get_device_properties(device)
    uuid = str(getattr(prop, "uuid", "")).lower().removeprefix("gpu-")
    states = {}
    for name in bench.MODELS:
        path = bench.checkpoint(weights, name)
        if bench.sha(path) != cfg["weights"][name]:
            raise ValueError(f"Checkpoint hash differs from P0-4: {name}")
        states[name] = bench.load_weights(path, name, info)
    out.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), Path(bench.__file__), ROOT / "experiments/kv_supplement/DLOPT9/training/net.py"]
    bench.atomic(out / "config.json", dict(
        protocol="P0-4 inference only; BF16 weights, KV and logits; FP32 RMS statistics",
        seed=9, steps=5000, gpu=prop.name, torch=str(torch.__version__), cuda=torch.version.cuda,
        rounds=bench.ROUNDS, batches=list(bench.BATCHES), prefill=bench.PREFILL, decode=bench.DECODE,
        weights=cfg["weights"], reference_sha256=bench.sha(REFERENCE),
        sources={p.name: bench.sha(p) for p in sources}, **info))
    torch.empty(1, device=device)
    bench.sync(device)
    rows = []
    for r, pos, name, batches in bench.schedule():
        gc.collect()
        torch.cuda.empty_cache()
        before = bench.compute_processes(uuid)
        model = bench.LM(name)
        model.load_state_dict(states[name])
        model.to(device=device, dtype=DTYPE)
        slot = []
        for batch in batches:
            ids = bench.tensor(val, 0, batch * (bench.PREFILL + bench.DECODE) - 1, device).view(batch, -1)
            slot.append(dict(round=r, position=pos, model=name, **measure(model, ids)))
            del ids
        del model
        after = bench.compute_processes(uuid)
        status = "single" if before == after == 1 else "unknown"
        rows.extend(dict(row, other_process_check=status) for row in slot)
        bench.write_csv(out / "rounds.csv", rows)
        print(f"Round {r}/{bench.ROUNDS} position {pos}: {name}", flush=True)
    table, pairs = summarize(rows)
    bench.write_csv(out / "benchmarks.csv", table)
    bench.write_csv(out / "paired.csv", pairs)
    checks = [x for x in rows if x["batch"] == 1]
    files = ("config.json", "rounds.csv", "benchmarks.csv", "paired.csv")
    bench.atomic(out / "complete.json", dict(
        status="timing_complete", rows=len(rows), single_process_observed=all(
            x["other_process_check"] == "single" for x in rows),
        max_abs_cache_error=max(x["cache_max_err"] for x in checks),
        max_cache_rmse=max(x["cache_rmse"] for x in checks),
        top1_mismatches=sum(1 - x["cache_top1_match"] for x in checks),
        checks=len(checks), sha256={fn: bench.sha(out / fn) for fn in files}))


def verify(out):
    done = bench.read_json(out / "complete.json")
    files = ("config.json", "rounds.csv", "benchmarks.csv", "paired.csv")
    if done["status"] != "timing_complete" or done["sha256"] != {f: bench.sha(out / f) for f in files}:
        raise ValueError("Incomplete or changed benchmark files")
    cfg = bench.read_json(out / "config.json")
    if cfg["reference_sha256"] != bench.sha(REFERENCE):
        raise ValueError("Different reference configuration")
    rows = bench.read_rows(out / "rounds.csv")
    for row in rows:
        for key in ("round", "position", "batch"):
            row[key] = int(row[key])
        for key in FIELDS:
            row[key] = float(row[key])
        groups = 8 if row["model"] in ("std8", "loop", "loop_norm") else 4
        if row["kv_mib"] != row["batch"] * groups:
            raise ValueError("Unexpected KV size for BF16 at 512 tokens and width 512")
    for name, expected in zip(("benchmarks.csv", "paired.csv"), summarize(rows)):
        if bench.read_rows(out / name) != [{k: str(v) for k, v in r.items()} for r in expected]:
            raise ValueError(f"Recomputed results differ in {name}")
    print("PASS: checksums, schedule, KV sizes, medians, MAD and paired ratios.")


def self_test():
    torch.set_num_threads(2)
    torch.manual_seed(9)
    for name in bench.MODELS:
        model = bench.LM(name, dim=32, heads=4, ffn=64, vocab=48).to(dtype=DTYPE)
        for b in (1, 2):
            result = measure(model, torch.randint(0, 48, (b, 12)), 8, 4)
            if result["kv_mib"] * 2**20 != 2 * 2 * b * 12 * 32 * model.kv_groups:
                raise AssertionError("Wrong KV byte count")
    rows = [dict(round=r, position=p, model=m, batch=b, **dict.fromkeys(FIELDS, 1.))
            for r, p, m, batches in bench.schedule() for b in batches]
    tables, pairs = summarize(rows)
    if len(rows) != 147 or len(tables) != 21 or len(pairs) != 75:
        raise AssertionError("Unexpected schedule or summary size")
    print("PASS: synthetic CPU BF16 checks only. No GPU measurement or result files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--self-test", action="store_true")
    modes.add_argument("--verify", type=Path, metavar="RESULT_DIR")
    for arg in ("weights", "validation", "out"):
        parser.add_argument("--" + arg, type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.verify:
        verify(args.verify)
    elif not all((args.weights, args.validation, args.out)):
        parser.error("supply --weights, --validation and --out, or use --self-test")
    else:
        run(args.weights, args.validation, args.out)
        verify(args.out)
