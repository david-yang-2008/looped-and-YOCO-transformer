"""Stage P1/P2. Match the fixed seed=9 training stream and evaluate terminal weights once."""
import argparse
import dataclasses
import math
from pathlib import Path
import statistics
import time

import torch
import torch.nn.functional as F

from run_controls import (Guard, Pause, SEED9, baseline, progress, read_json,
                          read_rows, sha, verify_stream, write_csv)
from net import LM
from probes import _examples, _ce
from train import HEAD, atomic, data_at, loss, tensor, validate

CORE = ("loop", "loop_norm", "yoco_tied", "yoco", "replay")
WINDOWS = ("local_last", "local_first")


@dataclasses.dataclass(frozen=True)
class Plan:
    steps: int = 5000
    seq: int = 512
    global_batch: int = 64
    batch: int = 4
    monitor_blocks: int = 64
    final_blocks: int = 192
    stories: int = 256

    @property
    def n(self):
        return self.global_batch * self.seq


def update(model, opt, tr, step, plan, device, bf):
    """One complete reference optimizer step. No model-specific data shuffling."""
    model.train()
    buf = tensor(tr, (step - 1) * plan.n, plan.n, device)
    opt.zero_grad(set_to_none=True)
    total = torch.zeros((), device=device)
    micro = plan.batch * plan.seq
    accum = plan.global_batch // plan.batch
    for k in range(accum):
        x = buf[k * micro:(k + 1) * micro + 1]
        ce = loss(model, x, plan.seq, bf)
        (ce / accum).backward()
        total += ce.detach() / accum
    g = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    value, gn = total.item(), g.item()
    if not math.isfinite(value):
        raise ValueError(f"Non-finite training CE at {step}")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return value, gn


@torch.no_grad()
def eval_blocks(model, val, p, device, bf, guard):
    # Same minibatches, targets, reduction and FP32 accumulator as train.validate.
    # Keep per-block values from the same forward, so P2 is auditable.
    model.eval()
    total = torch.zeros((), device=device)
    rows = []
    for start in range(0, p.final_blocks, p.batch):
        guard.check(10)
        i = p.monitor_blocks + start
        n = min(p.batch, p.final_blocks - start)
        x = tensor(val, i * p.seq, n * p.seq, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf):
            z = model(x[:-1].reshape(n, p.seq)).flatten(0, 1)
            ce = F.cross_entropy(z, x[1:])
            blocks = F.cross_entropy(z, x[1:], reduction="none").reshape(n, p.seq).mean(1)
        total += n * ce
        del z
        for j, v in enumerate(blocks.tolist(), i):
            rows.append(dict(block=j, first_target=j * p.seq + 1,
                             last_target=(j + 1) * p.seq, ce=v))
    final_ce = total.item() / p.final_blocks
    if not math.isfinite(final_ce) or not math.isclose(
            statistics.fmean(r["ce"] for r in rows), final_ce, rel_tol=0, abs_tol=5e-6):
        raise ValueError("Per-block CE does not reproduce the terminal evaluation")
    return final_ce, rows


@torch.no_grad()
def eval_stories(model, val, p, device, guard):
    # The same unmasked FP32 prediction used for the report's ce128 column.
    model.eval()
    ids, chunks, source, _ = _examples(val, p.stories)
    if len(ids) != p.stories or len(set(ids)) != p.stories or chunks.shape[1] != 160:
        raise ValueError("Incomplete story set")
    if p == Plan():
        original = [r["story"] for r in read_rows(SEED9 / "interventions.csv")
                    if r["variant"] == model.variant and r["step"] == "5000"]
        if source != "heldout_stories" or set(ids) != set(original) or len(original) != len(ids):
            raise ValueError("Story IDs differ from the archived report")
    rows = []
    with torch.autocast(device.type, enabled=False):
        for start in range(0, p.stories, 4):
            guard.check(10)
            x = torch.from_numpy(chunks[start:start+4]).to(device)
            values = _ce(model(x[:, :-1]), x, 32).tolist()
            if not all(map(math.isfinite, values)):
                raise ValueError("Nonfinite story loss")
            rows.extend(dict(story=sid, ce=v) for sid, v in zip(ids[start:start+4], values))
    return rows


def restored_metrics(path, start, p):
    rows = read_rows(path)[:start] if start else []
    if len(rows) != start:
        raise ValueError("Metrics missing for the checkpoint")
    for i, row in enumerate(rows, 1):
        if int(row["step"]) != i or int(row["tokens"]) != i * p.n or not all(
                math.isfinite(float(row[k])) for k in ("train_ce", "grad_norm", "tokens_per_s")):
            raise ValueError("Invalid or duplicate checkpoint metrics")
    return rows


def execute(model, seed, tr, val, info, out, estimate_min, guard, p=Plan()):
    device = next(model.parameters()).device
    bf = device.type == "cuda"
    cfg = dict(variant=model.variant, seed=seed, **dataclasses.asdict(p),
               accum=p.global_batch // p.batch, lr=0.0003, weight_decay=0.01, clip=1.,
               precision="bf16" if bf else "fp32", version=1, **info)
    out.mkdir(exist_ok=True, parents=True)
    config, last, log = out / "config.json", out / "last.pt", out / "metrics.csv"
    summary = out / "summary.json"
    if config.exists() and read_json(config) != cfg:
        raise ValueError("Experiment directory already holds a different configuration")
    if not last.exists() and (summary.exists() or log.exists()):
        # A crash before step 1 can leave a header-only log, but keep real evidence intact.
        if summary.exists() or read_rows(log):
            raise ValueError("Refusing to overwrite metrics with no matching checkpoint")
    atomic(config, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                            foreach=False)
    start, best, elapsed = 0, math.inf, 0.
    if last.is_file():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["config"] != cfg or not 1 <= state["step"] <= p.steps:
            raise ValueError("Incompatible checkpoint")
        start, best, elapsed = state["step"], state["best"], state["elapsed"]
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        if bf:
            torch.cuda.set_rng_state(state["gpu_rng"], device)
        del state
    rows = restored_metrics(log, start, p)
    if summary.exists():
        result = read_json(summary)
        if (start == p.steps and result.get("success") and
                all(result.get(k) == v for k, v in cfg.items()) and
                result.get("checkpoint_sha256") == sha(last) and
                all((out / name).exists() and sha(out / name) == check
                    for name, check in result["files"].items())):
            progress(100, "已完成，复核检查点与指标后跳过", eta_min=0)
            return result
        raise ValueError("Completion marker does not match checkpoint and metrics")

    # The 45-minute boundary is already subtracted by Guard. Reserve a further
    # 10% runtime margin and 60 s for final evaluation, serialization and pause.
    remaining_s = 60 * estimate_min * (p.steps - start) / p.steps
    guard.check(remaining_s * 1.10 + 60)
    (out / "paused.json").unlink(missing_ok=True)
    write_csv(log, rows, HEAD)
    if bf:
        torch.cuda.reset_peak_memory_stats(device)
    progress(99 * start / p.steps, f"从 {start}/{p.steps} 开始", eta_min=remaining_s / 60)
    clock = last_print = time.perf_counter()
    saved = step = start

    def save():
        nonlocal saved
        if step <= saved:
            return
        write_csv(log, rows, HEAD)
        atomic(last, dict(config=cfg, model=model.state_dict(), optimizer=opt.state_dict(),
                          step=step, best=best, elapsed=elapsed + time.perf_counter() - clock,
                          cpu_rng=torch.get_rng_state(),
                          gpu_rng=torch.cuda.get_rng_state(device) if bf else None), True)
        saved = step

    try:
        for i in range(start + 1, p.steps + 1):
            guard.check(60)
            if i in (1129,2001) and p==Plan() and model.variant in CORE:
                progress(99 * step/p.steps, f"第 {i} 步前固定权重 · 原批次与 10 个邻近批次")
                try:
                    from audit_controls import swap
                    swap(model,tr,i,p,device,guard,out)
                except Pause:
                    raise
                except Exception as exc:
                    atomic(out/f'control_{i}.error.json',dict(step=i,error=repr(exc)))
                    progress(99*step/p.steps,f"换批诊断未成功，保留训练进度 {i} · {exc}")
                finally:
                    if bf:torch.cuda.reset_peak_memory_stats(device)
            tic = time.perf_counter()
            value, gn = update(model, opt, tr, i, p, device, bf)
            speed = p.n / (time.perf_counter() - tic)
            peak = torch.cuda.max_memory_allocated(device) / 2**20 if bf else 0.
            monitor = i in (1, 50, 250, p.steps) or i % 100 == 0
            v = ppl = None
            if monitor:
                v = validate(model, val, 0, p.monitor_blocks, p.batch, p.seq, device, bf)
                best = min(best, v)
                ppl = math.exp(v)
            rows.append(dict(zip(HEAD, (i, i * p.n, value, gn, speed, peak, v, ppl))))
            step = i
            if monitor:
                save()
            if monitor or i % 10 == 0 or time.perf_counter() - last_print >= 4:
                last_print = time.perf_counter()
                eta = (p.steps - i) * (last_print - clock) / (i - start) / 60
                progress(99 * i / p.steps, f"{i}/{p.steps} · CE {value:.4f} · 梯度 {gn:.3f}",
                         f"{speed:,.0f} token/s", round(eta, 2),
                         step=i, grad_norm=gn, train_ce=value, val_ppl=ppl)
    except Pause:
        save()
        raise
    train_seconds = elapsed + time.perf_counter() - clock
    opt.zero_grad(set_to_none=True)
    progress(99, f"终评 {p.final_blocks} 块", eta_min=0.5)
    final_ce, blocks = eval_blocks(model, val, p, device, bf, guard)
    write_csv(out / "blocks.csv", blocks)
    files = ["metrics.csv", "blocks.csv"]
    if model.variant in WINDOWS:
        progress(99.5, f"故事配对样本 {p.stories} 篇", eta_min=0.25)
        write_csv(out / "stories.csv", eval_stories(model, val, p, device, guard))
        files.append("stories.csv")
    result = dict(**cfg, model=model.variant, success=True, tokens=p.steps * p.n,
                  seconds=train_seconds, final_ce=final_ce, final_ppl=math.exp(final_ce),
                  best_ppl=math.exp(best), final_targets=p.final_blocks * p.seq,
                  median_tok_s=statistics.median(float(r["tokens_per_s"]) for r in rows),
                  peak_mib=max(float(r["peak_allocated_mib"]) for r in rows),
                  clip_rate=sum(float(r["grad_norm"]) > 1 for r in rows) / len(rows),
                  gpu=torch.cuda.get_device_name(device) if bf else "CPU fixture",
                  torch=str(torch.__version__), checkpoint_sha256=sha(last),
                  files={name: sha(out / name) for name in files})
    atomic(summary, result)
    progress(100, f"终评 CE {final_ce:.6f} · PPL {result['final_ppl']:.6f}", eta_min=0)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", choices=CORE + WINDOWS, required=True)
    cli.add_argument("--seed", type=int, choices=(19, 29), required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--stop-file", type=Path)
    cli.add_argument("--estimate-min", type=float, help="Predicted full 5000-step runtime in minutes")
    a = cli.parse_args()
    if a.model in WINDOWS and a.seed != 19:
        cli.error("P2 is restricted to seed=19")
    estimate = a.estimate_min
    if estimate is None:
        estimate = float(baseline(a.model)["seconds"]) / 60
    if not math.isfinite(estimate) or estimate <= 0:
        cli.error("A positive runtime estimate is required")
    guard = Guard(a.stop_file)
    try:
        guard.check()
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA BF16 is required for matching the seed=9 protocol")
        torch.set_num_threads(2)
        torch.manual_seed(a.seed)
        progress(0, "核对训练流、验证流和分词器哈希")
        tr, val, info = data_at(a.data, 5000)
        verify_stream(info, a.model)
        execute(LM(a.model).cuda(), a.seed, tr, val, info, a.out, estimate, guard)
    except Pause as pause:
        a.out.mkdir(parents=True, exist_ok=True)
        log = a.out / "metrics.csv"
        step = len(read_rows(log)) if log.exists() else 0
        atomic(a.out / "paused.json", dict(step=step, reason=pause.reason, code=pause.code))
        progress(99 * step / 5000, pause.reason)
        return pause.code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
