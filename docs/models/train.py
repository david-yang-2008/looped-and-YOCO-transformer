"""三个具名脚本共用的单机训练流程。torchrun 每个进程只使用一张卡。"""

import argparse
import csv
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from batches import TokenStream, load_tokenizer
from prepare_data import ROOT, TOKENIZER_SHA


def arguments(mode):
    p = argparse.ArgumentParser(description=f"训练 {mode}，先用 --smoke 进行一步离线自检")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--smoke", action="store_true", help="使用随包 TinyStories 小样本，执行一步与一次验证，不保存")
    p.add_argument("--ffn-dim", type=int, choices=[1536, 2048], default=2048)
    p.add_argument("--seq", type=int, choices=[512, 1024], default=512)
    p.add_argument("--batch", type=int, default=1, help="每卡每次前向的序列数")
    p.add_argument("--accum", type=int, default=1, help="每次更新的梯度累积次数")
    p.add_argument("--steps", type=int, default=1000, help="目标总更新步数，含已完成的步")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=9)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=100, help="验证及保存间隔")
    p.add_argument("--eval-batches", type=int, default=8, help="验证时使用固定的前几个全局批次")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p.add_argument("--out", type=Path, default=ROOT / "runs", help="自动在此目录下创建同名模型子目录")
    p.add_argument("--resume", action="store_true", help="从当前输出目录的 last.pt 接续")
    a = p.parse_args()
    if min(a.batch, a.accum, a.steps, a.log_every, a.eval_every, a.eval_batches) < 1:
        p.error("批量、步数与间隔都应为正整数")
    if not math.isfinite(a.lr) or a.lr <= 0:
        p.error("学习率无效")
    if a.smoke:
        if a.resume:
            p.error("离线自检没有检查点，不能用于续训")
        a.steps = a.eval_batches = 1
        a.data_dir = ROOT / "sample"
    return a


def setup(device_type):
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    if device_type == "cuda":
        if torch.cuda.device_count() < world or local >= torch.cuda.device_count():
            raise RuntimeError(f"本机仅可见 {torch.cuda.device_count()} 张 CUDA 卡，当前请求 {world} 张。"
                               "请检查 CUDA 版 PyTorch 与 CUDA_VISIBLE_DEVICES。")
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
        print(f"rank {rank}/{world}  {device}  {torch.cuda.get_device_name(device)}", flush=True)
    else:
        device = torch.device("cpu")
        torch.set_num_threads(max(1, min(4 // world, torch.get_num_threads())))
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    return rank, world, device


def average(tensor):
    if dist.is_initialized():
        dist.all_reduce(tensor)
        tensor.div_(dist.get_world_size())
    return tensor.item()


def loss_on(net, stream, index, device, bf16):
    x, y = stream.get(index, device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
        logits = net(x)
        return F.cross_entropy(logits.flatten(0, 1), y.flatten())


@torch.no_grad()
def validate(net, stream, n, device, bf16):
    net.eval()
    total = torch.zeros((), device=device)
    for i in range(n):
        total += loss_on(net, stream, i, device, bf16)
    net.train()
    return average(total / n)


def save_atomically(obj, path):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


FIELDS = ["step", "tokens", "train_ce", "grad_norm", "tokens_per_s", "peak_allocated_mib",
          "val_ce", "val_ppl"]


def open_log(path, start):
    # 从最后一次成功保存的步数恢复，避免把中断后重跑的步数记录两遍。
    if start and path.exists():
        with path.open(encoding="utf-8") as file:
            rows = [r for r in csv.DictReader(file) if r.get("step", "").isdigit()
                    and int(r["step"]) <= start and None not in r.values()]
        tmp = path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="", encoding="utf-8") as file:
            w = csv.DictWriter(file, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, path)
    elif not start or not path.exists():
        with path.open("w", newline="", encoding="utf-8") as file:
            csv.DictWriter(file, fieldnames=FIELDS).writeheader()


def train(Model, args, rank, world, device):
    torch.manual_seed(args.seed)
    load_tokenizer()
    train_set, val_set = [
        TokenStream(args.data_dir, split, args.seq, args.batch, world, rank)
        for split in ("train", "validation")
    ]
    if train_set.digest == val_set.digest:
        raise ValueError("训练集和验证集内容相同，请检查数据")
    if args.steps * args.accum > train_set.batches:
        raise ValueError(f"数据不足。按当前设置可训练 {train_set.batches // args.accum} 步。"
                         "请增加训练语料或降低 --steps。")
    if args.eval_batches > val_set.batches:
        raise ValueError(f"请将 --eval-batches 设为不超过 {val_set.batches}")
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    precision = "bf16" if bf16 else "fp32"
    config = dict(mode=Model.mode, ffn_dim=args.ffn_dim, seq=args.seq, batch=args.batch,
                  accum=args.accum, world=world, lr=args.lr, seed=args.seed, precision=precision,
                  tokenizer_sha256=TOKENIZER_SHA, train_sha256=train_set.digest,
                  validation_sha256=val_set.digest, eval_batches=args.eval_batches)
    folder = args.out / Model.mode
    checkpoint = folder / "last.pt"
    log = folder / "metrics.csv"
    start, best = 0, float("inf")
    model = Model(ffn_dim=args.ffn_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, foreach=False)
    if args.resume and checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["config"] != config:
            changed = [k for k in config if config[k] != state["config"].get(k)]
            raise ValueError(f"续训配置与上次不符 {changed}，请还原或换 --out")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start, best = state["step"], state["best_ce"]
        del state
    elif rank == 0 and not args.smoke and folder.exists() and any(folder.iterdir()):
        if not (args.resume and (folder / 'config.json').is_file() and not checkpoint.exists() and
                all(f.name in {"config.json", "metrics.csv", "best.pt.tmp", "best.pt", "last.pt.tmp"}
                    for f in folder.iterdir())):
            raise FileExistsError(f"{folder} 非空。若有 last.pt 请加 --resume，否则换一个 --out 目录。")
        # 首次保存完成前中断，无权重可恢复。只备份本次输出目录，不覆盖已有日志。
        old = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if any(old.get(k) != v for k, v in config.items()):
            raise ValueError(f"{folder} 不是当前配置的未完成任务，请换 --out")
        backup = folder.with_name(f"{folder.name}_incomplete_{time.time_ns()}")
        folder.rename(backup)
        print(f"没有 last.pt，未完成的输出已保留在 {backup}，将从头开始。")
    elif args.resume and rank == 0:
        print(f"{Model.mode} 还没有检查点，将从第 0 步开始。", flush=True)

    if start >= args.steps:
        if rank == 0:
            print(f"{Model.mode} 已做到 {start} 步，跳过。")
        return
    net = DDP(model, device_ids=[device.index] if device.type == "cuda" else None) if world > 1 else model
    per_update = train_set.global_size * args.accum
    if rank == 0:
        print(f"{Model.mode} | {sum(p.numel() for p in model.parameters()):,} 参数 | "
              f"{precision} | 每次更新 {per_update:,} tokens | {start} → {args.steps}", flush=True)
        if not args.smoke:
            folder.mkdir(parents=True, exist_ok=True)
            open_log(log, start)
            info = dict(config, torch_version=str(torch.__version__), target_steps=args.steps,
                        data_dir=str(args.data_dir.resolve()), eval_every=args.eval_every)
            (folder / "config.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(start + 1, args.steps + 1):
        tic = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for micro in range(args.accum):
            index = (step - 1) * args.accum + micro
            sync = net.no_sync() if world > 1 and micro < args.accum - 1 else nullcontext()
            with sync:
                loss = loss_on(net, train_set, index, device, bf16)
                total += loss.detach()
                (loss / args.accum).backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if args.smoke:
            if any(p.grad is None for p in model.parameters()) or not model.embed.weight.grad.norm().item() > 0:
                raise RuntimeError("存在未参与反向传播的参数或词嵌入没有梯度")
            if world > 1:
                probe = model.embed.weight.grad[:64].contiguous().clone()
                dist.broadcast(probe, src=0)
                torch.testing.assert_close(probe, model.embed.weight.grad[:64], atol=0, rtol=0)
        optimizer.step()
        train_ce = average(total / args.accum)
        if not math.isfinite(train_ce):
            raise FloatingPointError("训练损失出现非有限数")
        speed = per_update / (time.perf_counter() - tic)
        peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0
        evaluate = step == 1 or step % args.eval_every == 0 or step == args.steps
        val_ce, ppl = None, None
        if evaluate:
            val_ce = validate(net, val_set, args.eval_batches, device, bf16)
            if not math.isfinite(val_ce):
                raise FloatingPointError("验证损失出现非有限数")
            ppl = math.exp(val_ce) if val_ce < 700 else float("inf")

        if rank == 0:
            if step == start + 1 or step % args.log_every == 0 or evaluate:
                extra = f" val_ce={val_ce:.4f} val_ppl={ppl:.2f}" if evaluate else ""
                print(f"step={step} train_ce={train_ce:.4f} grad={grad.item():.3f} "
                      f"tokens/s={speed:.0f} peak={peak:.0f}MiB{extra}", flush=True)
            if not args.smoke:
                with log.open("a", encoding="utf-8", newline="") as file:
                    csv.writer(file).writerow([step, step * per_update, train_ce, grad.item(),
                                              speed, peak, val_ce, ppl])
                if evaluate:
                    base = dict(config=config, model=model.state_dict(), step=step, val_ce=val_ce)
                    if val_ce < best:
                        best = val_ce
                        save_atomically(base, folder / "best.pt")
                    save_atomically(dict(base, optimizer=optimizer.state_dict(), best_ce=best), checkpoint)
                    print(f"已保存 {checkpoint}", flush=True)
        if evaluate and world > 1:
            dist.barrier()
    if args.smoke and rank == 0:
        print(f"SMOKE OK | {Model.mode} | {world} 个进程 | TinyStories 小样本，仅自检，未保存模型。")


def run(Model):
    args = arguments(Model.mode)
    rank, world, device = setup(args.device)
    try:
        train(Model, args, rank, world, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
