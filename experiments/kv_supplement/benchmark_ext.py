"""P0-4. Alternating synchronized train/decode measurements on a single GPU.

One model at a time. Every round starts from an unmodified seed=9 checkpoint.
Timed optimizer steps are discarded. FP32 inference follows the report's LM
(including prefill logits and dynamic KV concatenation); no special inference kernels.
"""
import argparse
import csv
import gc
import math
from pathlib import Path
import statistics
import subprocess
import time

import torch

from run_controls import (Guard, Pause, progress, read_json, read_rows, sha,
                          verify_stream, write_csv)
from net import LM
from train import atomic, data_at, tensor
from train_ext import CORE, Plan, update

MODELS = ("std4", "std8", *CORE)
BATCHES = (1, 16, 64)
ROUNDS = len(MODELS)
PREFILL, DECODE = 384, 128
STATS = ("train_tok_s", "train_peak_mib", "prefill_ms", "decode_tok_s",
         "decode_ms_per_step", "peak_mib", "kv_mib", "prefill_peak_mib",
         "decode_peak_mib", "base_mib", "decode_increment_mib")
CONTRASTS = (("loop_norm", "loop"), ("yoco_tied", "loop"), ("yoco", "loop_norm"),
             ("replay", "loop_norm"), ("replay", "yoco"))


def schedule():
    # Rotating the starting point by 3 (coprime to 7) balances every position.
    for r in range(ROUNDS):
        for pos in range(len(MODELS)):
            variant = MODELS[(pos + 3 * r) % len(MODELS)]
            b = (pos + r) % len(BATCHES)
            yield r + 1, pos + 1, variant, BATCHES[b:] + BATCHES[:b]


def checkpoint(weights, name):
    choices = [weights / f"{name}_s9" / "last.pt", weights / name / "last.pt",
               weights / f"{name}_s9.pt", weights / f"{name}.pt"]
    path = next((p for p in choices if p.is_file()), None)
    if not path:
        raise FileNotFoundError(f"No 5000-step seed=9 checkpoint for {name} under {weights}")
    return path


def load_weights(path, name, info):
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = dict(variant=name, seed=9, steps=5000, seq=512, global_batch=64,
                    lr=0.0003, precision="bf16", **info)
    if state["step"] != 5000 or any(state["config"].get(k) != v for k, v in expected.items()):
        raise ValueError(f"Wrong checkpoint metadata for {name}")
    if not all(t.dtype == torch.float32 and torch.isfinite(t).all() for t in state["model"].values()):
        raise ValueError("Corrupted weights or incompatible model dtype")
    return state["model"]


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak(device):
    return torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.


def compute_processes(uuid):
    # PID namespaces differ across cloud containers. Count visible processes on
    # this exact GPU instead of comparing a host PID with the container PID.
    try:
        data = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
            text=True, timeout=4, stderr=subprocess.DEVNULL)
        pids = {row[1].strip() for row in csv.reader(data.splitlines())
                if len(row) == 2 and row[0].strip().lower().removeprefix("gpu-") == uuid
                and row[1].strip().isdigit()}
    except (OSError, subprocess.SubprocessError):
        return None
    if len(pids) > 1:
        raise RuntimeError("Multiple compute processes visible on the benchmark GPU")
    return len(pids) or None


@torch.inference_mode()
def inference(model, ids, prefill=PREFILL, decode=DECODE, check=False):
    model.eval()
    batch, total = ids.shape
    assert total == prefill + decode
    device = ids.device
    # Warm each shape, including the prefill projection and one-token cache path.
    cache = {}
    model(ids[:, :prefill], cache=cache)
    for i in range(prefill, prefill + min(decode, 8)):
        model(ids[:, i:i+1], cache=cache)
    del cache
    sync(device)
    base = torch.cuda.memory_allocated(device) / 2**20 if device.type == "cuda" else 0.
    cache = {}
    reset(device)
    start = time.perf_counter()
    model(ids[:, :prefill], cache=cache)
    sync(device)
    prefill_s = time.perf_counter() - start
    pre_peak = peak(device)
    reset(device)
    start = time.perf_counter()
    for i in range(prefill, total):
        if i == total - 1:
            final = model(ids[:, i:i+1], cache=cache)
        else:
            model(ids[:, i:i+1], cache=cache)
    sync(device)
    decode_s = time.perf_counter() - start
    dec_peak = peak(device)
    kv_bytes = sum(x.numel() * x.element_size() for kv in cache.values() for x in kv)
    expected = 2 * batch * total * model.dim * model.kv_groups * 4
    if kv_bytes != expected or len(cache) != model.kv_groups:
        raise ValueError("KV size inconsistent with FP32 cache")
    if not torch.isfinite(final).all():
        raise ValueError("Nonfinite logits")
    err = None
    if check:
        err = (model(ids)[:, -1] - final[:, -1]).abs().max().item()
        if not math.isfinite(err) or err > 0.02:
            raise ValueError(f"Full vs incremental cache discrepancy {err}")
    return dict(batch=batch, prefill_ms=1000 * prefill_s,
                decode_tok_s=batch * decode / decode_s, decode_ms_per_step=1000 * decode_s / decode,
                peak_mib=max(pre_peak, dec_peak), prefill_peak_mib=pre_peak,
                decode_peak_mib=dec_peak, base_mib=base, decode_increment_mib=dec_peak - base,
                kv_mib=kv_bytes / 2**20, cache_max_err=err)


def training(model, tr, round_number, p=Plan()):
    device = next(model.parameters()).device
    bf = device.type == "cuda"
    opt = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.01, foreach=False)
    initial = 1 + 3 * (round_number - 1)
    update(model, opt, tr, initial, p, device, bf)  # Includes lazy optimizer state allocation
    reset(device)
    times = []
    for step in (initial + 1, initial + 2):
        sync(device)
        tic = time.perf_counter()
        update(model, opt, tr, step, p, device, bf)
        times.append(time.perf_counter() - tic)
    return dict(train_tok_s=2 * p.n / sum(times), train_peak_mib=peak(device),
                train_s_1=times[0], train_s_2=times[1])


def measure(weights, name, tr, val, r, pos, batches, guard, device):
    model = LM(name)
    model.load_state_dict(weights)
    model.to(device)
    slot = []
    for batch in batches:
        guard.check()
        ids = tensor(val, 0, batch * (PREFILL + DECODE) - 1, device).reshape(batch, -1)
        observed = inference(model, ids, check=batch == 1)
        slot.append(dict(model=name, round=r, position=pos, **observed))
        del ids
    guard.check()
    # No model updates until every inference batch has used the terminal weights.
    train_row = training(model, tr, r)
    return [dict(row, **train_row) for row in slot]


def summarize_rows(rows):
    summary = []
    for name in MODELS:
        for batch in BATCHES:
            sample = sorted((r for r in rows if r["model"] == name and int(r["batch"]) == batch),
                            key=lambda r: int(r["round"]))
            if [int(x["round"]) for x in sample] != list(range(1, ROUNDS + 1)):
                raise ValueError(f"Incomplete timing set for {name} B={batch}")
            row = dict(model=name, batch=batch, rounds=ROUNDS)
            for metric in STATS:
                values = [float(x[metric]) for x in sample]
                if not all(math.isfinite(v) for v in values):
                    raise ValueError(f"Nonfinite {metric}")
                row[metric] = statistics.median(values)
                row[metric + "_mad"] = statistics.median(abs(v - row[metric]) for v in values)
            if batch == 1:
                row["cache_max_err"] = max(float(x["cache_max_err"]) for x in sample)
            else:
                row["cache_max_err"] = None
            summary.append(row)
    return summary


def paired(rows):
    index = {(int(r["round"]), r["model"], int(r["batch"])): r for r in rows}
    data = []
    for a, b in CONTRASTS:
        for batch in BATCHES:
            for field in ("train_tok_s", "prefill_ms", "decode_tok_s", "peak_mib",
                          "decode_peak_mib", "kv_mib"):
                if field == "train_tok_s" and batch != 1:
                    continue
                deltas, ratios = [], []
                for r in range(1, ROUNDS + 1):
                    x, y = (float(index[r, name, batch][field]) for name in (a, b))
                    deltas.append(x - y)
                    if y:
                        ratios.append(x / y)
                data.append(dict(left=a, right=b, metric=field,
                                 batch=batch if field != "train_tok_s" else "",
                                 median_left_minus_right=statistics.median(deltas),
                                 median_left_over_right=statistics.median(ratios) if len(ratios) == ROUNDS else None,
                                 left_greater=sum(x > 0 for x in deltas), rounds=ROUNDS))
    return data


def execute(weights, data, out, guard):
    guard.check()
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expose exactly one BF16-capable CUDA GPU for the paired benchmark")
    torch.set_num_threads(2)
    torch.manual_seed(9)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda", 0)
    prop = torch.cuda.get_device_properties(device)
    uuid = str(getattr(prop, "uuid", "")).lower().removeprefix("gpu-")
    out.mkdir(exist_ok=True, parents=True)
    progress(0, "核对训练流、验证流与 7 组权重")
    tr, val, info = data_at(data, 5000)
    paths = {key: checkpoint(weights, key) for key in MODELS}
    for key in MODELS:
        verify_stream(info, key)
    cfg = dict(**info, gpu=prop.name, gpu_uuid=uuid, torch=str(torch.__version__),
               cuda=torch.version.cuda, seed=9, steps=5000,
               weights={k: sha(v) for k, v in paths.items()}, rounds=ROUNDS,
               prefill=PREFILL, decode=DECODE, batches=list(BATCHES),
               inference="FP32, teacher forcing, dynamic torch.cat cache, full prefill logits",
               training="BF16 autocast, FP32 masters, AdamW, batch 4 x 16 x 512",
               timing="CUDA synchronized perf_counter; repeated round medians and MAD",
               warmup="each slot: prefill + 8 decode per batch, 1 full train update",
               timed="each slot: 1 prefill + 128 decode per batch, 2 train updates on a disposable model",
               memory="PyTorch max_memory_allocated in MiB, including model and input IDs",
               training_repetition="training columns repeat for each inference B; only 7 train slots per model",
               limits="No direct HBM counters. Speed includes model, dynamic cache and Python overhead.")
    config, output, raw = out / "config.json", out / "summary.json", out / "rounds.csv"
    if config.exists() and read_json(config) != cfg:
        raise ValueError("Changed device, source or protocol. Use a new benchmark output directory.")
    if raw.exists() and not config.exists():
        raise ValueError("Cannot resume timings without their provenance")
    atomic(config, cfg)
    if output.exists():
        done = read_json(output)
        if (done.get("success") and done["config"] == cfg and done["raw_sha256"] == sha(raw)
                and len(done["benchmarks"]) == len(MODELS) * len(BATCHES)):
            progress(100, "已核验测速归档，跳过", eta_min=0)
            return done
        raise ValueError("Inconsistent benchmark completion marker")
    rows = read_rows(raw) if raw.exists() else []
    slots = list(schedule())
    expected = [(r, pos, model, batch) for r, pos, model, batches in slots for batch in batches]
    actual = [(int(x["round"]), int(x["position"]), x["model"], int(x["batch"])) for x in rows]
    if len(actual) % len(BATCHES) or actual != expected[:len(actual)]:
        raise ValueError("Inconsistent partial timings")
    states = {}
    for name, path in paths.items():
        guard.check()
        states[name] = load_weights(path, name, info)
    # Establish our own CUDA context before the first process snapshot.
    torch.empty(1, device=device)
    sync(device)
    start = time.perf_counter()
    previous = len(rows) // len(BATCHES)
    for i, (r, pos, name, batches) in enumerate(slots[previous:], previous + 1):
        guard.check()
        gc.collect()
        torch.cuda.empty_cache()
        before = compute_processes(uuid)
        slot = measure(states[name], name, tr, val, r, pos, batches, guard, device)
        after = compute_processes(uuid)
        rows.extend(dict(row, other_process_check="single" if before == after == 1 else "unknown")
                    for row in slot)
        write_csv(raw, rows)
        eta = (time.perf_counter() - start) * (len(slots) - i) / (i - previous) / 60
        progress(99 * i / len(slots), f"第 {r}/{ROUNDS} 轮 · {name} · {i}/{len(slots)}",
                 f"{slot[0]['train_tok_s']:,.0f} 训练 token/s", round(eta, 2))
    benchmarks = summarize_rows(rows)
    write_csv(out / "benchmarks.csv", benchmarks)
    write_csv(out / "paired.csv", paired(rows))
    result = dict(success=True, config=cfg, benchmarks=benchmarks, raw_sha256=sha(raw),
                  single_process_observed=all(x["other_process_check"] == "single" for x in rows))
    atomic(output, result)
    progress(100, f"7 组 × 3 个推理批量 · {ROUNDS} 轮中位数", eta_min=0)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "data", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--stop-file", type=Path)
    args = cli.parse_args()
    try:
        execute(args.weights, args.data, args.out, Guard(args.stop_file))
    except Pause as pause:
        progress(0, pause.reason)
        return pause.code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
