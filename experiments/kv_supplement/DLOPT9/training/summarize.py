"""Aggregate completed DLOPT 9 runs. No GPU, checkpoints, or plotting package required."""
import argparse
import csv
import json
import math
import random
import statistics as stats
from collections import defaultdict
from html import escape
from pathlib import Path


NAMES = ("std8", "std4", "loop", "loop_norm", "yoco_tied", "yoco", "replay",
         "local_last", "local_first", "local_all")
FIELDS = ("variant", "seed", "steps", "tokens", "params", "non_embed", "depth", "kv_groups",
          "kv_mib_fp32", "final_ce", "final_ppl", "best_ppl", "median_tok_s", "peak_mib",
          "clip_rate", "seconds", "decode_tok_s")
PROBES = ("n", "ce128", *(f"L{i}" for i in range(1, 9)), "L5_7", "L5_8", "L6_8",
          "first4", "all8", "late_minus_early", "L8_minus_L5")
CONTRASTS = (
    ("loop", "std4", "同一参数量下再执行一轮"),
    ("loop", "std8", "相同深度下共享参数"),
    ("yoco", "std8", "相同深度下组合方案"),
    ("yoco", "loop", "同时改变归一化与 KV"),
    ("loop_norm", "loop", "重算 KV 时分轮归一化"),
    ("yoco", "yoco_tied", "末层共享时分轮归一化"),
    ("yoco_tied", "loop", "共用归一化时共享末层 KV"),
    ("yoco", "loop_norm", "分轮归一化时共享末层 KV"),
    ("replay", "loop_norm", "分轮归一化时共享对应层 KV"),
    ("yoco", "replay", "末层共享与对应层共享"),
    ("local_last", "yoco", "仅第 8 次保留全局读取"),
    ("local_first", "yoco", "仅第 5 次保留全局读取"),
    ("local_all", "yoco", "第二轮全部局部读取"),
    ("local_last", "local_first", "同窗口预算下互换全局读取位置"),
    ("local_last", "local_all", "第 8 次恢复全局读取"),
    ("local_first", "local_all", "第 5 次恢复全局读取"),
)
COMPARE = ("final_ce", "final_ppl", "best_ppl", "params", "kv_mib_fp32", "median_tok_s",
           "decode_tok_s", "peak_mib", "clip_rate")
DELTA = tuple("delta_" + col for col in COMPARE)
CONTEXT = ("steps", "tokens", "seed")
PAIRS = ("L8_minus_L5", "L8_minus_L5_7", "late_minus_early")


def number(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def read_csv(path):
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as src:
            yield from csv.DictReader(src)


def write_csv(dest, names, rows):
    with dest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=names, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def probe_values(row):
    vals = {k: number(row.get(k)) for k in PROBES}
    for metric, a, b in zip(PAIRS, ("L8", "L8", "L5_8"), ("L5", "L5_7", "first4")):
        if vals[a] is not None and vals[b] is not None:
            vals[metric] = vals[a] - vals[b]
    return vals


def load_runs(out, warnings):
    runs = []
    for path in sorted(out.glob("*_s*/done.json")):
        try:
            row = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(row, dict) or row.get("success") is False:
                raise ValueError("没有成功完成")
            for k in CONTEXT:
                row[k] = int(row[k])
            if row["variant"] not in NAMES or path.parent.name != f"{row['variant']}_s{row['seed']}":
                raise ValueError("目录与完成标记不一致")
            if any(number(row.get(k)) is None for k in ("final_ce", "final_ppl")):
                raise ValueError("缺少有效的最终验证结果")
        except (KeyError, ValueError, TypeError, OSError) as exc:
            warnings.append(f"跳过 {path.parent.name}，{exc}")
            continue
        probe = path.parent / f"probe_{row['steps']:05d}"
        row["path"] = path.parent
        row["probe"] = probe
        summary = next(read_csv(probe / "summary.csv"), None)
        if summary:
            row.update(probe_values(summary))
        runs.append(row)
    return sorted(runs, key=lambda x: (x["steps"], x["tokens"], x["seed"], NAMES.index(x["variant"])))


def effects(runs):
    groups = defaultdict(dict)
    for run in runs:
        groups[tuple(run[k] for k in CONTEXT)][run["variant"]] = run
    for key, group in groups.items():
        context = dict(zip(CONTEXT, key))
        terms = [([a, b], [1, -1], a + " - " + b, title) for a, b, title in CONTRASTS]
        terms.append((["yoco", "loop_norm", "yoco_tied", "loop"], [1, -1, -1, 1],
                      "(yoco - loop_norm) - (yoco_tied - loop)", "分轮归一化与末层 KV 共享的交互"))
        for names, signs, expr, title in terms:
            if not all(name in group for name in names):
                continue
            row = dict(context, contrast=expr, question=title)
            for field in COMPARE:
                values = [number(group[name].get(field)) for name in names]
                if None not in values:
                    row["delta_" + field] = sum(v * s for v, s in zip(values, signs))
            yield row


def across_seeds(dest, rows, label, metrics):
    names = ("steps", "tokens", label)
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in names)].append(row)
    result = []
    for key, members in groups.items():
        group = dict(zip(names, key))
        for field in metrics:
            valid = [(r["seed"], number(r.get(field))) for r in members]
            valid = [(s, v) for s, v in valid if v is not None]
            if valid:
                seeds, values = zip(*valid)
                result.append(dict(group, metric=field, seeds=" ".join(map(str, seeds)),
                                   n_seeds=len(values), mean=stats.fmean(values),
                                   sd=stats.stdev(values) if len(values) > 1 else None))
    write_csv(dest, (*names, "metric", "seeds", "n_seeds", "mean", "sd"), result)
    return result


def bootstrap(values, count):
    """Story is the resampling unit. Use the same draws for equal-sized comparisons."""
    n = len(values)
    if n < 2:
        return None, None
    # Choices from a fixed PRNG are portable and independent of installed libraries.
    rng = random.Random(966)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(count))

    def quantile(p):
        x = (count - 1) * p
        lo = int(x)
        return means[lo] + (x - lo) * (means[lo + 1] - means[lo])

    return quantile(.025), quantile(.975)


def paired(runs, count, warnings):
    groups = defaultdict(dict)
    for row in runs:
        variant = row["variant"]
        if variant not in ("std8", "loop", "yoco", "loop_norm", "yoco_tied", "replay"):
            continue
        data = {}
        for story in read_csv(row["probe"] / "interventions.csv"):
            sid = story.get("story")
            if not sid or sid in data:
                warnings.append(f"{row['path'].name} 的故事标识缺失或重复，已跳过该组配对")
                data = {}
                break
            data[sid] = probe_values(story)
        if data:
            groups[tuple(row[k] for k in CONTEXT)][variant] = data
    for key, models in groups.items():
        comparisons = [(a, None) for a in models]
        comparisons += [(a, b) for a, b, _ in CONTRASTS if a in models and b in models]
        for left, right in comparisons:
            a, b = models[left], models.get(right)
            ids = sorted(a if b is None else a.keys() & b.keys())
            if b is not None and (len(ids) != len(a) or len(ids) != len(b)):
                warnings.append(f"{left} 与 {right} 在种子 {key[-1]} 有 {len(ids)} 篇共同故事")
            for metric in (PAIRS if b is None else (*PAIRS, "ce128")):
                values = [a[s][metric] - (b[s][metric] if b is not None else 0)
                          for s in ids if a[s].get(metric) is not None
                          and (b is None or b[s].get(metric) is not None)]
                if not values:
                    continue
                lo, hi = bootstrap(values, count)
                yield dict(zip(CONTEXT, key)) | dict(left=left, right=right, metric=metric,
                    n=len(values), mean=stats.fmean(values), ci025=lo, ci975=hi,
                    n_positive=sum(v > 0 for v in values))


def curves(runs, dest):
    """One line per run. Reduce visual noise without using future observations."""
    palette = ("#202c40", "#8b9db6", "#2468be", "#0292af", "#915d9a",
               "#cc5018", "#0a7952", "#99541a", "#d72853", "#7564c8")
    colors = dict(zip(NAMES, palette))
    plots = []
    for run in runs:
        train, val = [], []
        bucket = []
        interval = max(1, min(25, run["steps"] // 100))
        for item in read_csv(run["path"] / "metrics.csv"):
            x = number(item.get("step"))
            if x is None or x > run["steps"]:
                continue
            loss, ppl = number(item.get("train_ce")), number(item.get("val_ppl"))
            if loss is not None:
                bucket.append(loss)
                if len(bucket) == interval or x == run["steps"]:
                    train.append((x, stats.fmean(bucket)))
                    bucket.clear()
            if ppl is not None and ppl > 0:
                val.append((x, math.log10(ppl)))
        plots.append((run["variant"], run["seed"], train, val))

    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="800" viewBox="0 0 1120 800">',
           '<rect width="100%" height="100%" fill="#fff"/>',
           '<g fill="#22364b" font-family="Arial, sans-serif" font-size="15">']
    present = [v for v in NAMES if any(p[0] == v for p in plots)]
    for i, name in enumerate(present):
        x, y = 85 + (i % 5) * 200, 30 + (i // 5) * 24
        svg.append(f'<path d="M{x} {y-5}h26" stroke="{colors[name]}" stroke-width="3"/>')
        svg.append(f'<text x="{x+35}" y="{y}">{escape(name)}</text>')
    xmax = max([r["steps"] for r in runs] or [1])
    for col, title in ((2, "Training CE  /  block mean (up to 25 logged steps)"),
                       (3, "Validation perplexity  /  log scale")):
        top = 112 + (col - 2) * 355
        svg.append(f'<text x="85" y="{top-19}" font-size="18" font-weight="bold">{title}</text>')
        all_y = [v for line in plots for _, v in line[col]]
        if not all_y:
            svg.append(f'<text x="85" y="{top+40}">No completed metrics</text>')
            continue
        pad = max(.01, (max(all_y) - min(all_y)) * .055)
        low, high = min(all_y) - pad, max(all_y) + pad
        for j in range(6):
            x, y = 85 + j * 196, top + j * 51
            tick = high - (high - low) * j / 5
            label = f"{10**tick:.3g}" if col == 3 else f"{tick:.3f}"
            svg.append(f'<path d="M85 {y}h980" stroke="#dce4ec"/>')
            svg.append(f'<text x="75" y="{y+5}" text-anchor="end">{label}</text>')
            svg.append(f'<text x="{x}" y="{top+279}" text-anchor="middle">{xmax*j/5:g}</text>')
        svg.append(f'<text x="575" y="{top+302}" text-anchor="middle">Optimizer step</text>')
        for item in plots:
            name, seed = item[:2]
            points = [(85 + x / xmax * 980, top + 255 * (high - y) / (high - low)) for x, y in item[col]]
            if not points:
                continue
            xy = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
            svg.append(f'<polyline points="{xy}" stroke="{colors[name]}" stroke-width="1.8" '
                       f'fill="none" opacity=".85"><title>{name} seed {seed}</title></polyline>')
            svg.append(f'<circle cx="{points[-1][0]}" cy="{points[-1][1]}" r="3" fill="{colors[name]}"/>')
    dest.write_text("\n".join(svg + ["</g></svg>"]), encoding="utf-8")


def report(dest, runs, aggregates, intervals, count, warnings):
    lines = ["# 循环 Transformer 与 KV 共享", "",
             f"已收录 {len(runs)} 次完成训练的结果。运行中的任务和缺少对照的比较不会计作零。", "",
             "![训练交叉熵与验证困惑度](training_curves.svg)", "",
             "每条线对应一次训练。图上方为分段平均训练交叉熵，下方为对数刻度的验证困惑度。", "",
             "## 最终验证结果", "",
             "|模型|种子|步数|训练 token|验证 CE|验证 PPL|KV 组数|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in runs:
        lines.append(f"|{r['variant']}|{r['seed']}|{r['steps']}|{r['tokens']:,}|"
                     f"{float(r['final_ce']):.5f}|{float(r['final_ppl']):.4f}|{r.get('kv_groups','')}|")
    lines += ["", "## 配对消融", "",
              "差值按左项减右项计算。验证 CE 为负差值时左项更好。只对同一步数、训练 token 数和种子的模型作差，再跨种子取均值。单种子没有样本标准差。", "",
              "|比较|步数|训练 token|种子数|验证 CE 差值均值|样本标准差|",
              "|---|---:|---:|---:|---:|---:|"]
    for r in aggregates:
        if r["metric"] == "delta_final_ce":
            sd = "—" if r["sd"] is None else f"{r['sd']:.5f}"
            lines.append(f"|{r['contrast']}|{r['steps']}|{r['tokens']:,}|{r['n_seeds']}|{r['mean']:+.5f}|{sd}|")
    lines += ["", "在独立归一化条件下，比较 yoco 与 loop_norm 可测量末层 KV 共享的影响。比较 yoco 与 replay 可单独考察读取位置。交互项衡量分轮归一化使 KV 共享的效应改变了多少。", "",
              "## 远端遮挡", "",
              "表内是同一故事上第 8 次与第 5 次调用分别遮挡远端后的 CE 增量之差，单位为 nats/token。正数表示第 8 次调用对该遮挡更敏感。", "",
              "|模型|种子|步数|故事数|第 8 次减第 5 次|95% 区间|",
              "|---|---:|---:|---:|---:|---:|"]
    for r in intervals:
        if not r["right"] and r["metric"] == "L8_minus_L5":
            ci = "—" if r["ci025"] is None else f"[{r['ci025']:+.5f}, {r['ci975']:+.5f}]"
            lines.append(f"|{r['left']}|{r['seed']}|{r['steps']}|{r['n']}|{r['mean']:+.5f}|{ci}|")
    lines += ["", f"按故事标识配对，有放回重采样 {count:,} 次，随机种子 966，取 2.5% 和 97.5% 分位数。区间只反映当前权重下的故事抽样变化，未覆盖训练种子波动，也未校正多重比较。", "",
              "第 5 至 7 次联合遮挡的结果直接来自联合干预，不能把三次单独遮挡的结果相加。late_minus_early 表示后四次联合遮挡减前四次联合遮挡。ce128 为无干预的故事目标损失，与整体验证 CE 分开统计。", "",
              "## 数据文件", "",
              "- [每次训练](summary.csv) 和 [跨种子均值与样本标准差](summary_across_seeds.csv) 包括模型规模、缓存、训练速度及最终遮挡均值。KV 存储只计算 FP32 键值张量。训练峰值显存、解码速度单独记录。",
              "- [分种子对照](effects_by_seed.csv) 和 [跨种子效应](effects_across_seeds.csv) 使用最终验证 CE 作为主要比较指标。不同模型的计算量可能不同。",
              "- [故事级配对](paired_bootstrap.csv) 中 right 留空表示单模型层间差，填写时表示同一故事上左模型的指标减右模型的指标。",
              "- [各阶段梯度](gradients.csv) 和 [逐层统计](layers.csv) 合并各次探针。梯度的 layer=0 按参数类型拼接各物理层。相同 KV 被强制复用时，余弦为 1 由架构决定。"]
    if warnings:
        lines.extend(["", "## 数据检查", "", *["- " + msg for msg in warnings]])
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args(argv)
    if args.bootstrap < 2:
        parser.error("--bootstrap must be at least 2")
    warnings = []
    runs = load_runs(args.out, warnings)
    dest = args.out / "results"
    dest.mkdir(exist_ok=True, parents=True)
    write_csv(dest / "summary.csv", (*FIELDS, *PROBES), runs)
    across_seeds(dest / "summary_across_seeds.csv", runs, "variant", (*FIELDS[4:], *PROBES))
    contrasts = list(effects(runs))
    write_csv(dest / "effects_by_seed.csv", (*CONTEXT, "contrast", "question", *DELTA), contrasts)
    aggregates = across_seeds(dest / "effects_across_seeds.csv", contrasts, "contrast", DELTA)
    intervals = list(paired(runs, args.bootstrap, warnings))
    write_csv(dest / "paired_bootstrap.csv", (*CONTEXT, "left", "right", "metric", "n", "mean",
              "ci025", "ci975", "n_positive"), intervals)
    for src, dst in (("grad.csv", "gradients.csv"), ("layers.csv", "layers.csv")):
        rows = [dict(r, seed=run["seed"], steps=run["steps"], tokens=run["tokens"])
                for run in runs for path in sorted(run["path"].glob("probe_*/" + src))
                for r in read_csv(path)]
        header = list(rows[0]) if rows else ["variant", "step", "seed", "steps", "tokens"]
        write_csv(dest / dst, header, rows)
    curves(runs, dest / "training_curves.svg")
    report(dest / "README.md", runs, aggregates, intervals, args.bootstrap, warnings)
    for warning in warnings:
        print(warning)
    print(f"{len(runs)} runs, {len(contrasts)} contrasts, {len(intervals)} paired estimates -> {dest}")


if __name__ == "__main__":
    main()
