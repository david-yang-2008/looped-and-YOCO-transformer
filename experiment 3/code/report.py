"""Build a paired task-3 report from runs/<arm>_s<seed>/done.json."""

import argparse
import csv
import json
import math
import re
import statistics
from decimal import Decimal
from pathlib import Path


ARMS = ("R", "W", "S", "WS", "D", "C", "F")
MATCH = ("steps", "tokens", "protocol", "gpu", "torch", "precision",
         "train_sha256", "validation_sha256")
METRICS = ("final_ce", "final_ppl", "params", "kv_mib_bf16", "median_tok_s",
           "peak_mib", "clip_rate", "seconds")
INTERACTION = "(WS-W)-(S-R)"
CONTRASTS = {
    name: name.split("-")
    for name in ("W-R", "W-C", "S-R", "WS-W", "WS-S", "WS-D", "F-WS", "WS-R")
}
CONTRASTS[INTERACTION] = ["WS", "W", "S", "R"]


def _read(path, arm, seed):
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}, "缺少 done.json"
    except (OSError, ValueError, RecursionError):
        return {}, "文件不可读或 JSON 无效"
    if not isinstance(data, dict):
        return {}, "JSON 不是对象"
    if (data.get("arm") != arm or type(data.get("seed")) is not int
            or data["seed"] != seed):
        return {}, "arm 或 seed 与目录不符"
    if data.get("success") is not True:
        return {}, "未成功"
    for key in MATCH:
        value = data.get(key)
        if key in ("steps", "tokens"):
            if type(value) is not int or value <= 0:
                return {}, f"{key} 无效"
        elif not isinstance(value, str) or not value.strip():
            return {}, f"{key} 缺失或无效"
    for key in METRICS:
        if key not in data and key not in ("final_ce", "final_ppl"):
            continue
        value = data.get(key)
        try:
            valid = (type(value) in (int, float) and math.isfinite(value)
                     and value >= 0 and not (key == "final_ppl" and value == 0))
        except OverflowError:
            valid = False
        if not valid:
            return {}, f"{key} 无效"
    if data["precision"] != "bf16" or not data["protocol"].startswith("task3-"):
        return {}, "排除模拟运行或未知协议"
    expected = dict(steps=5000, seq=512, batch=4, accum=16, monitor=64, final=192,
                    global_batch=64, tokens=163840000, final_targets=98304,
                    params=33694208 if arm in ("S","WS","D","F") else 33169920,
                    kv_mib_bf16=4 if arm in ("R","S") else 2.5 if arm=="F" else 2.25)
    if any(data.get(k) != v for k,v in expected.items()):
        return {}, "训练、终评或结构与预设不一致"
    if not math.isclose(math.log(data["final_ppl"]),data["final_ce"],abs_tol=1e-7):
        return {}, "CE 与 PPL 不一致"
    return data, ""


def _pair(name, arms, records):
    missing = [f"{a} {records[a]['reason']}" if a in records else f"缺 {a}"
               for a in arms if a not in records or records[a]["reason"]]
    if missing:
        return {"reason": "，".join(missing)}
    runs = [records[a] for a in arms]
    mismatch = [k for k in MATCH if any(r[k] != runs[0][k] for r in runs[1:])]
    if mismatch:
        return {"reason": "不一致 " + ", ".join(mismatch)}

    # Subtract the decimal values as written to avoid spurious wins at a tie.
    ce = [Decimal(str(r["final_ce"])) for r in runs]
    delta = ce[0] - ce[1]
    pct = None
    if name == INTERACTION:
        delta -= ce[2] - ce[3]
    else:
        left, right = (Decimal(str(r["final_ppl"])) for r in runs)
        pct = float((left - right) * 100 / right)
    delta = float(delta)
    if not math.isfinite(delta) or (pct is not None and not math.isfinite(pct)):
        return {"reason": "差值溢出"}
    return dict(group=runs[0]["group"], delta_ce=delta, ppl_pct=pct,
                outcome="胜" if delta < 0 else "负" if delta > 0 else "平", reason="")


def _stats(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    avg = statistics.mean(values) if values else None
    try:
        sd = statistics.stdev(values) if len(values) > 1 else None
    except OverflowError:
        sd = statistics.stdev(Decimal(str(v)) for v in values)
    return avg, sd


def _summary(name, pairs):
    missed = ",".join(str(p["seed"]) for p in pairs if p["reason"])
    # Match within each seed and also avoid pooling different training settings.
    groups = sorted({p["group"] for p in pairs if not p["reason"]})
    for group in groups or [""]:
        rows = [p for p in pairs if p.get("group") == group]
        mean, sd = _stats(rows, "delta_ce")
        pct, pct_sd = _stats(rows, "ppl_pct")
        outcomes = [p["outcome"] for p in rows]
        yield dict(contrast=name, group=group, n=len(rows),
                   mean_delta_ce=mean, sd_delta_ce=sd, mean_ppl_pct=pct,
                   sd_ppl_pct=pct_sd, wins=outcomes.count("胜"),
                   ties=outcomes.count("平"), losses=outcomes.count("负"),
                   missing_seeds=missed)


def _csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value, spec=".6f"):
    if value is None:
        return "—"
    display = format(value, spec)
    if value != 0 and (abs(value) >= 1e10 or Decimal(display) == 0):
        return format(value, "+.3e" if spec.startswith("+") else ".3e")
    return display


def _markdown(runs, pairs, summaries):
    lines = [
        "# 任务三训练结果", "",
        "R 为 Replay，W 和 C 分别限制 AB、CD 的窗口，S 对 AB 的输出投影分轮。"
        "WS 组合 W 与 S，D 在 W 上分轮 CD 的输出投影，F 在 WS 上重算第二轮 AB 的 KV（可选）。",
        "",
        "优先看 W−C 的窗口位置和 WS−D 的投影位置，两者分别在等预算下换位。"
        "WS−W、S−R 包含多出的 524,288 个参数。WS−R 是两项改动合计的部署效果。"
        "交互项为负只说明短窗下特化的相对效果更好，仍要检查实际损失方向。",
        "",
        "按目录中出现的种子检查配对。仅统计成功且步数、词元数、协议、GPU、PyTorch、"
        "精度和训练集、验证集哈希均相同的结果。不同配置分组列出，详见 [runs.csv](runs.csv)。",
        "",
        "## 配对汇总", "",
        "ΔCE 为左减右，负值计胜。PPL 变化为每个种子的（左 / 右 − 1）× 100%。"
        "交互项只比较 CE，负值表示在 W 上加入 S 的降损更多。"
        "各种子等权，样本标准差需至少两对。缺配种子按比较项列出，原因见 [pairs.csv](pairs.csv)。",
        "",
        "|比较|组|配对数|ΔCE 均值|样本标准差|PPL 均值变化 (%)|样本标准差 (百分点)|胜/平/负|缺配种子|",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in summaries:
        lines.append(
            f"|{s['contrast']}|{s['group'] or '—'}|{s['n']}|{_fmt(s['mean_delta_ce'], '+.6f')}|"
            f"{_fmt(s['sd_delta_ce'])}|{_fmt(s['mean_ppl_pct'], '+.4f')}|"
            f"{_fmt(s['sd_ppl_pct'], '.4f')}|{s['wins']}/{s['ties']}/{s['losses']}|"
            f"{s['missing_seeds'] or '—'}|")
    lines.extend(["", "## 逐种子差值", "", "|比较|组|种子|ΔCE|PPL 变化 (%)|结果|",
                  "|---|---|---:|---:|---:|---|"])
    for p in pairs:
        if not p["reason"]:
            lines.append(f"|{p['contrast']}|{p['group']}|{p['seed']}|"
                         f"{_fmt(p['delta_ce'], '+.6f')}|{_fmt(p['ppl_pct'], '+.4f')}|{p['outcome']}|")
    if not any(not p["reason"] for p in pairs):
        lines.extend(["", "暂无有效配对。"])
    lines.extend(["", "## 单次训练", "",
                  "|种子|方案|组|步数|CE|PPL|参数量|BF16 KV (MiB)|中位词元/s|峰值 (MiB)|裁剪比例|用时 (s)|状态|",
                  "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
    for r in runs:
        cells = [_fmt(r.get(k), spec) for k, spec in zip(
            METRICS, (".6f", ".5f", ".0f", ".2f", ".0f", ".1f", ".4f", ".1f"))]
        lines.append(f"|{r['seed']}|{r['arm']}|{r.get('group', '—')}|{r.get('steps', '—')}|"
                     + "|".join(cells) + f"|{r['reason'] or '成功'}|")
    return "\n".join(lines) + "\n"


def build(root: Path):
    """Rebuild all four derived files without writing into run directories."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    by_seed, groups = {}, {}
    for folder in sorted(root.iterdir()):
        match = re.fullmatch(r"([A-Z]+)_s(0|[1-9][0-9]*)", folder.name)
        if not match or match[1] not in ARMS or not folder.is_dir():
            continue
        arm, seed = match[1], int(match[2])
        data, reason = _read(folder / "done.json", arm, seed)
        row = dict(data, arm=arm, seed=seed, reason=reason)
        if not reason:
            signature = tuple(data[k] for k in MATCH)
            row["group"] = groups.setdefault(signature, len(groups) + 1)
        by_seed.setdefault(seed, {})[arm] = row

    seeds = sorted(by_seed)
    runs = [by_seed[s][a] for s in seeds for a in ARMS if a in by_seed[s]]
    pairs, summaries = [], []
    for name, arms in CONTRASTS.items():
        rows = [dict(contrast=name, seed=s, **_pair(name, arms, by_seed[s])) for s in seeds]
        pairs.extend(rows)
        summaries.extend(_summary(name, rows))
    _csv(root / "runs.csv", ("arm", "seed", "group", "reason", *METRICS, *MATCH, "success"), runs)
    _csv(root / "pairs.csv", ("contrast", "seed", "group", "delta_ce", "ppl_pct",
                              "outcome", "reason"), pairs)
    _csv(root / "summary.csv", list(summaries[0]), summaries)
    (root / "report.md").write_text(_markdown(runs, pairs, summaries), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="?", default=Path("runs"))
    build(parser.parse_args().runs)
