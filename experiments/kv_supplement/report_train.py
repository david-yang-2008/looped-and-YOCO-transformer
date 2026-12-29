"""P0-4/P1/P2 reporting. Reads only released metrics, never trains or opens weights."""
import json
import math
import os
from pathlib import Path
import statistics as st

from run_controls import HASHES, read_json, read_rows, sha, write_csv

CORE = ("loop", "loop_norm", "yoco_tied", "yoco", "replay")
MODELS = ("std4", "std8", *CORE)
WINDOW = ("local_last", "local_first")
SEEDS = (9, 19, 29)
BATCHES = (1, 16, 64)
PAIRS = (("yoco_tied", "loop"), ("yoco", "loop_norm"), ("replay", "loop_norm"),
         ("replay", "yoco"), ("loop_norm", "loop"), ("yoco", "yoco_tied"))
COLORS = ("#00689B", "#BF4D00", "#00735B")
MARKS = ("o", "s", "^")
INK = "#172D42"
DIM = "#455C70"


def save(path, content):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content.rstrip() + "\n", encoding="utf8")
    os.replace(tmp, path)


def f(value, dec=5, signed=False):
    if value is None:
        return "--"
    return format(value, ("+" if signed else "") + "." + str(dec) + "f")


def tex(path, caption, columns, rows, note):
    def escape(x):
        return str(x).replace("_", r"\_").replace("%", r"\%")
    def cells(values):
        return " & ".join(escape(x) for x in values) + r" \\"
    spec = "l" + "r" * (len(columns) - 1)
    save(path, "\n".join([
        r"% Requires graphicx. Insert outside a table or figure.",
        r"\begin{center}\begingroup\footnotesize",
        r"\textbf{" + escape(caption) + r"}\par\smallskip",
        r"\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.13}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}" + spec + r"@{}}\hline",
        cells(columns), r"\hline", *[cells(row) for row in rows],
        r"\hline\end{tabular}}",
        r"\par\smallskip\raggedright " + escape(note) + r"\par",
        r"\endgroup\end{center}"]))


def mdtable(columns, rows):
    return "\n".join(["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |",
                      *["| " + " | ".join(map(str, row)) + " |" for row in rows]])


def stats(values):
    xs = list(values)
    return dict(n=len(xs), mean=st.fmean(xs), sd=st.stdev(xs) if len(xs) >= 2 else None,
                minimum=min(xs), maximum=max(xs))


def aggregate(records):
    seed_stats, paired = {}, {}
    for name in CORE:
        seed_stats[name] = {metric: stats(item[metric] for item in records[name].values())
                            for metric in ("ce", "ppl")}
        seed_stats[name]["seeds"] = list(records[name])
    for left, right in PAIRS:
        common = [s for s in SEEDS if s in records[left] and s in records[right]]
        out = {"left": left, "right": right, "seeds": common}
        for metric in ("ce", "ppl"):
            by_seed = {s: records[left][s][metric] - records[right][s][metric] for s in common}
            values = list(by_seed.values())
            neg, pos = sum(x < 0 for x in values), sum(x > 0 for x in values)
            out[metric] = dict(**stats(values), by_seed=by_seed, n_negative=neg, n_positive=pos,
                               n_equal=len(values) - neg - pos,
                               same_direction=(len(values) == max(neg, pos)) if len(values) > 1 else None)
        paired[f"{left} - {right}"] = out
    return seed_stats, paired


def check_run(entry, variant, seed, ref):
    if not (entry["success"] in (True, "True") and entry["variant"] == variant and
            int(entry["seed"]) == seed and int(entry["steps"]) == 5000 and
            int(entry["tokens"]) == 163840000 and
            all(ref[k] == entry[k] for k in HASHES)):
        raise ValueError("训练预算、终态或数据哈希不一致")
    ce, ppl = float(entry["final_ce"]), float(entry["final_ppl"])
    if not (math.isfinite(ce) and math.isfinite(ppl) and ce > 0 and
            math.isclose(math.exp(ce), ppl, rel_tol=1e-7)):
        raise ValueError("CE 或 PPL 无效")
    return dict(ce=ce, ppl=ppl)


def load_runs(root, warnings):
    ref = {r["variant"]: r for r in read_rows(root / "DLOPT9" / "data" / "experiments.csv")}
    data = {}
    for model in (*CORE, *WINDOW):
        data[model] = {9: check_run(ref[model], model, 9, ref[model])}
        phase = "P2" if model in WINDOW else "P1"
        for seed in ((19,) if phase == "P2" else (19, 29)):
            src = root / "artifacts" / f"{phase}-{model}_s{seed}" / "summary.json"
            if src.is_file():
                try:
                    entry=read_json(src)
                    if entry.get('final_targets')!=98304 or any(sha(src.parent/k)!=entry['files'][k] for k in ('metrics.csv','blocks.csv')):
                        raise ValueError('终评目标数或指标文件校验失败')
                    blocks=read_rows(src.parent/'blocks.csv')
                    if [int(x['block']) for x in blocks]!=list(range(64,256)) or abs(st.fmean(float(x['ce']) for x in blocks)-entry['final_ce'])>5e-6:
                        raise ValueError('终评块记录不一致')
                    if [int(r['step']) for r in read_rows(src.parent/'metrics.csv')]!=list(range(1,5001)):
                        raise ValueError('训练日志更新步不完整')
                    status=root/'artifacts'/'task_status.json'
                    if status.is_file() and any(t['id']==src.parent.name and t['status']=='failed' for t in read_json(status)):
                        raise ValueError('调度记录标记为失败')
                    data[model][seed] = check_run(entry, model, seed, ref[model])
                except (KeyError, TypeError, ValueError, OSError, OverflowError) as e:
                    warnings.append(f"{model} seed={seed} 未纳入，{e}")
    return data


def direction(row):
    a, n = row["ce"]["n_negative"], row["ce"]["n"]
    if n == 1:
        return "仅有单种子"
    if a == n:
        return "左侧均较低"
    if row["ce"]["n_positive"] == n:
        return "右侧均较低"
    return "方向不一致或有平局"


def seed_tables(dest, runs, estimates, contrasts):
    rows = []
    for name in CORE:
        for s in SEEDS:
            record = runs[name].get(s, {})
            rows.append(dict(model=name, seed=s, ce=record.get("ce"), ppl=record.get("ppl"),
                             status="available" if record else "unavailable"))
    write_csv(dest / "train_results.csv", rows)
    write_csv(dest / "train_summary.csv", [
        dict(model=name, metric=k, seeds=" ".join(map(str, e["seeds"])), **e[k])
        for name, e in estimates.items() for k in ("ce", "ppl")])
    write_csv(dest / "train_paired.csv", [
        dict(contrast=label, metric=k, seeds=" ".join(map(str, e["seeds"])),
             **{f"seed_{s}": e[k]["by_seed"].get(s) for s in SEEDS},
             **{key: value for key, value in e[k].items() if key != "by_seed"})
        for label, e in contrasts.items() for k in ("ce", "ppl")])
    ppl_rows, ce_rows = [], []
    for metric, output in [("ppl", ppl_rows), ("ce", ce_rows)]:
        for name in CORE:
            e = estimates[name][metric]
            output.append([name, *[f(runs[name].get(s, {}).get(metric), 6) for s in SEEDS],
                           e["n"], f(e["mean"], 6), f(e["sd"], 6)])
        tex(dest / f"train_{metric}.tex", f"Final {metric.upper()} by initialization",
            ["Model", *[f"Seed {s}" for s in SEEDS], "n", "Mean", "SD"], output,
            "Final weights at step 5000, 192 validation blocks. Sample SD requires at least two runs. "
            "Dashes denote missing or undefined values. Seed 9 used a different GPU from new runs.")
    paired_rows = []
    for metric in ("ce", "ppl"):
        rows = []
        for label, e in contrasts.items():
            m = e[metric]
            rows.append([label, *[f(m["by_seed"].get(s), 5, True) for s in SEEDS],
                         f(m["mean"], 5, True), f(m["sd"], 5), f"{m['n_negative']}/{m['n']}"])
        tex(dest / f"train_paired_{metric}.tex", f"Within-seed differences in {metric.upper()}",
            ["Left - right", "Seed 9", "Seed 19", "Seed 29", "Mean", "SD", "Lower"], rows,
            "Lower counts pairs with a lower score on the left. A seed enters only when both runs are complete. "
            "SD is the sample standard deviation of paired differences.")
        if metric == "ce":
            paired_rows = [row + [direction(e)] for row, e in zip(rows, contrasts.values())]
    count = sum(len(runs[n]) - 1 for n in CORE)
    headline = f"核心消融完成 {count}/10 组新增训练"
    if not count:
        headline += "，目前仅有 seed=9 基线"
    elif count < 10:
        headline += "，仅汇总已完成的配对"
    comments = []
    for label in ("yoco_tied - loop", "yoco - loop_norm", "replay - yoco"):
        e = contrasts[label]
        metric = e["ce"]
        comments.append(f"- {label} 的配对 CE 均差为 {metric['mean']:+.6f} nat，"
                        f"左侧在 {metric['n_negative']}/{metric['n']} 对中更低，{direction(e)}。")
    md = "\n\n".join([
        "## P1　初始化种子与终评表现", headline + "。",
        "每组使用相同顺序的 163,840,000 个训练目标。终评取第 5,000 步权重，在相同的 192 块、98,304 个目标上计算。"
        "原 seed=9 在 RTX 3090 上运行。新种子的硬件或浮点实现可能不同，差异无法全部归因于初始化。",
        "### 终评 PPL", mdtable(["模型", "Seed 9", "Seed 19", "Seed 29", "n", "均值", "样本 SD"], ppl_rows),
        "### 终评 CE（nat/目标）", mdtable(["模型", "Seed 9", "Seed 19", "Seed 29", "n", "均值", "样本 SD"], ce_rows),
        "### 同种子内的 CE 差", mdtable(["左减右", "Seed 9", "Seed 19", "Seed 29", "均差", "差值 SD", "左侧更低", "方向"], paired_rows),
        "\n".join(comments),
        "每行只使用左右两项都完成的种子。负值说明左侧更低。均值按训练种子等权平均，SD 的分母为 n−1。"
        "缺项或单个观测的 SD 用 `--` 表示。逐种子 PPL 差见 `report/train_paired.csv`。"
        "每项最多三个种子，结果只描述已观测的方向与离散程度，无法判断总体显著性。"])
    save(dest / "train_summary.md", md)
    return headline, md


def bench_tables(dest, src):
    obj = read_json(src)
    rows = obj["benchmarks"]
    index = {(r["model"], r["batch"]): r for r in rows}
    if (obj.get("success") is not True or len(rows) != len(MODELS) * len(BATCHES) or
        any(index[m, b]["rounds"] != 7 for m in MODELS for b in BATCHES)):
        raise ValueError("7 组 × 3 批量或 7 轮测速不完整")
    if (src.parent / "rounds.csv").exists() and obj.get("raw_sha256") != sha(src.parent / "rounds.csv"):
        raise ValueError("原始测速日志校验不符")
    tr, inf = [], []
    for model in MODELS:
        rec = index[model, 1]
        tr.append([model, f(rec["train_tok_s"] / 1000, 2), f(rec["train_tok_s_mad"] / 1000, 2),
                   f(rec["train_peak_mib"], 1)])
        for b in BATCHES:
            r = index[model, b]
            inf.append([model, b, f(r["prefill_ms"], 2), f(r["decode_tok_s"], 1),
                        f(r["prefill_peak_mib"], 1), f(r["decode_peak_mib"], 1),
                        f(r["peak_mib"], 1), f(r["kv_mib"], 1)])
    tex(dest / "bench_train.tex", "Training on one GPU, seven alternating rounds",
        ["Model", "k token/s", "MAD (k token/s)", "Peak (MiB)"], tr,
        "BF16 autocast. Median over seven slots, each with one warm-up and two measured optimizer steps. "
        "MAD is the median absolute deviation.")
    tex(dest / "bench_inference.tex", "FP32 inference, 384 prefix and 128 teacher-forced tokens",
        ["Model", "B", "Pre (ms)", "Tok/s", "Pre peak", "Dec peak", "Peak", "KV"], inf,
        "Median over seven slots. Peaks and KV are in MiB. Peak is the median of per-slot maxima. "
        "Tok/s sums over the batch. KV counts only cached keys and values at length 512.")
    def pct(a, b, batch, metric):
        return 100 * (index[a, batch][metric] / index[b, batch][metric] - 1)
    gpu = obj["config"]["gpu"]
    aa, bb = "yoco", "loop_norm"
    md = "\n\n".join([
        "## P0-4　单卡交替测速",
        f"设备为 {gpu}。每轮轮换模型位置，7 轮中每组各占一次每个位置。"
        + ("每个测量时段前后的 GPU 进程快照均只见一个计算进程。"
           if obj.get("single_process_observed") else "部分 GPU 进程快照不可见，独占性未完全核实。"),
        "### 训练",
        "训练使用 BF16 混合精度、微批 4、累积 16。每轮从原权重重新载入，先预热一次更新，再同步计时两次更新。"
        "短时测速更新不写回原权重。表列 7 轮中位数与中位绝对偏差（MAD）。",
        mdtable(["模型", "千 token/s", "MAD（千 token/s）", "分配峰值 MiB"], tr),
        f"按各组中位数之比，loop_norm 相对 loop 的训练吞吐变化为 {pct('loop_norm','loop',1,'train_tok_s'):+.2f}%。"
        "旧表涵盖不同卡与时段的完整训练，此处仅比较同卡短时测量。",
        "### 推理",
        "沿用 FP32 推理。每批先预热 384 个位置和 8 步解码，再完整计时 384 个位置的 prefill 和 128 步真实 token 递推。"
        "吞吐为整批合计。每轮取 PyTorch 已分配显存的阶段峰值与全程峰值，再对 7 轮取中位数。",
        mdtable(["模型", "B", "预填充 ms", "解码 token/s", "预填充峰值 MiB", "解码峰值 MiB", "全程峰值 MiB", "KV MiB"], inf),
        f"B=64 时，yoco 相对 loop_norm 的 KV 从 {index[bb,64]['kv_mib']:.0f} 降到 {index[aa,64]['kv_mib']:.0f} MiB。"
        f"全程峰值变化 {pct(aa,bb,64,'peak_mib'):+.2f}%，解码峰值变化 {pct(aa,bb,64,'decode_peak_mib'):+.2f}%，"
        f"解码吞吐变化 {pct(aa,bb,64,'decode_tok_s'):+.2f}%。",
        "预填充保留所有位置的词表投影，动态缓存使用 `torch.cat` 创建新张量。权重、投影与临时张量都会占用显存，"
        "KV 减半不意味着显存峰值也减半。吞吐还受拷贝、调度与计算影响，未直接采集显存带宽计数器。"
        "上文百分比按各组中位数之比计算，同轮配对比值的中位数另列于 `P0-4/paired.csv`。"])
    return md, index, obj


def window_tables(dest, folder, runs):
    available = [m for m in WINDOW if 19 in runs[m]]
    rows = [[m, f(runs[m].get(19, {}).get("ce"), 6), f(runs[m].get(19, {}).get("ppl"), 6)] for m in WINDOW]
    intro = "## P2　单次全局读取位置\n\n预设方向为 CE(local_last) − CE(local_first)，负值对应 WWWG 较低。"
    if available:
        intro += "\n\n" + mdtable(["模型", "Seed 19 CE", "Seed 19 PPL"], rows)
    if len(available) < 2 or not (folder / "summary.json").exists():
        return intro + "\n\n未取得完整的 seed=19 窗口配对结果，未计算该次复验的区间。", None
    data = read_json(folder / "summary.json")
    if (data["seed"] != 19 or not data["success"] or data["blocks"] != 192 or data["stories"] != 256 or
        data["direction"] != "CE(local_last) - CE(local_first)" or not math.isclose(
            runs[WINDOW[0]][19]["ce"] - runs[WINDOW[1]][19]["ce"], data["final_ce_delta"], abs_tol=1e-9)):
        raise ValueError("P2 差值方向、终评量或样本数不符")
    lo, hi = data["story_ci95"]
    table = [["Final blocks", 192, f(data["final_ce_delta"], 6, True), "--", "--", data["block_n_negative"]],
             ["Probe stories", 256, f(data["story_mean"], 6, True), f(lo, 6, True),
              f(hi, 6, True), data["story_n_negative"]]]
    tex(dest / "window_paired.tex", "WWWG minus GWWW, seed 19",
        ["Unit", "n", "Mean delta CE", "2.5%", "97.5%", "Negative"], table,
        "The 95% interval is a paired story bootstrap with fixed weights, 5000 resamples and seed 966. "
        "It does not quantify training-seed uncertainty.")
    crossing = "包含零" if lo <= 0 <= hi else "完全低于零" if hi < 0 else "完全高于零"
    md = "\n\n".join([
        intro,
        f"终评 CE 差为 {data['final_ce_delta']:+.6f} nat，192 块中有 {data['block_n_negative']} 块为负。"
        f"独立故事探针的平均 CE 差为 {data['story_mean']:+.6f} nat，256 篇中有 {data['story_n_negative']} 篇为负。"
        f"其配对 95% 区间为 [{lo:+.6f}, {hi:+.6f}]，{crossing}。",
        "终评使用 192 个连续验证块，故事探针另取 256 篇各末尾 32 个预测目标。按故事哈希配对，以种子 966 有放回重采样 "
        "5,000 次，提取均差的 2.5% 与 97.5% 分位数。该区间仅衡量固定权重下故事抽样的变化。"])
    return md, data


STYLE = {
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5,
    "axes.titleweight": "bold", "axes.labelsize": 8.5, "axes.titlepad": 9,
    "text.color": INK, "axes.edgecolor": "#A0ACB8", "axes.labelcolor": DIM,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.linewidth": .6, "xtick.color": DIM, "ytick.color": INK, "ytick.major.size": 0,
    "xtick.major.size": 2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.frameon": False, "legend.fontsize": 8.3, "pdf.fonttype": 42,
    "axes.axisbelow": True, "savefig.facecolor": "white",
}


def export(plt, fig, dest, name):
    try:
        for suffix in ("pdf", "png"):
            temp = dest / f"{name}.{suffix}.tmp"
            fig.savefig(temp, format=suffix, dpi=400, facecolor="white", transparent=False)
            os.replace(temp, dest / f"{name}.{suffix}")
    finally:
        plt.close(fig)


def dots_axis(ax, labels, title, unit):
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - .48, -.52)
    ax.tick_params(axis="y", pad=5)
    ax.set_title(title, loc="left")
    ax.set_xlabel(unit)
    ax.grid(axis="x", color="#D8E1E9", linewidth=.6)
    for i in range(1, len(labels), 2):
        ax.axhspan(i - .49, i + .49, color="#F3F6F8", zorder=-5)
    ax.margins(x=.09)
    ax.locator_params(axis="x", nbins=4)


def plot_seeds(plt, dest, runs, paired):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw={"width_ratios": [1, 1.2]})
    fig.subplots_adjust(left=.11, right=.979, bottom=.18, top=.74, wspace=.67)
    dots_axis(axes[0], CORE, "a   Terminal perplexity", "PPL   /   lower is better")
    dots_axis(axes[1], list(paired), "b   Paired loss differences", "Left minus right   /   nats per target")
    axes[1].axvline(0, lw=1, color=DIM, linestyle=(0, (3, 2)))
    seeds = [s for s in SEEDS if any(s in runs[m] for m in CORE)]
    for i, seed in enumerate(seeds):
        j = SEEDS.index(seed)
        offset = .21 * (i - (len(seeds) - 1) / 2)
        present = [m for m in CORE if seed in runs[m]]
        points = [(k, v["ce"]["by_seed"][seed]) for k, v in enumerate(paired.values()) if seed in v["seeds"]]
        style = dict(s=28, c=COLORS[j], marker=MARKS[j], edgecolors="white", linewidths=.45, zorder=4)
        axes[0].scatter([runs[m][seed]["ppl"] for m in present], [CORE.index(m)+offset for m in present],
                        label=f"Seed {seed}  ({len(present)}/5 models)", **style)
        axes[1].scatter([x for _, x in points], [k+offset for k, _ in points], **style)
    axes[1].set_xlim(right=max(.001, axes[1].get_xlim()[1]))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(.5,.987),
               handletextpad=.35, columnspacing=1.6)
    export(plt, fig, dest, "train_seeds")


def log_axis(ax):
    from matplotlib.ticker import NullLocator
    lo, hi = ax.get_xlim()
    ticks = [m * 10.**k for k in range(-3, 8) for m in (1, 2, 5) if lo < m * 10.**k < hi]
    if len(ticks) > 6:
        ticks = ticks[::2]
    ax.set_xticks(ticks, [f"{v:g}" if v < 1000 else f"{v/1000:g}k" for v in ticks])
    ax.xaxis.set_minor_locator(NullLocator())


def plot_bench(plt, dest, index):
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.65))
    fig.subplots_adjust(left=.11, right=.98, bottom=.096, top=.86, hspace=.51, wspace=.41)
    panels = [
        ("train_tok_s", "a   BF16 training", "Thousand tokens/s", 1000),
        ("prefill_ms", "b   FP32 prefill", "384 positions   /   ms (log base 10)", 1),
        ("decode_tok_s", "c   FP32 decode", "Aggregate tokens/s (log base 10)", 1),
        ("peak_mib", "d   Inference peak allocation", "Peak MiB (log base 10)", 1)]
    for ax, (metric, title, unit, scale) in zip(axs.flat, panels):
        training = metric == "train_tok_s"
        dots_axis(ax, MODELS, title, unit)
        if not training:
            ax.set_xscale("log")
        endpoints = []
        for j, batch in enumerate((1,) if training else BATCHES):
            y = [i + (0 if training else .21 * (j - 1)) for i in range(len(MODELS))]
            x = [index[m, batch][metric] / scale for m in MODELS]
            errors = [index[m, batch][metric + "_mad"] / scale for m in MODELS]
            endpoints.extend(value + sign * e for value, e in zip(x, errors) for sign in (-1, 1))
            ax.errorbar(x, y, xerr=errors, fmt="D" if training else MARKS[j],
                        color=INK if training else COLORS[j], ms=4, elinewidth=1.15, capsize=1.8,
                        label="Training" if training else f"Inference B={batch}")
        if not training:
            low, high = min(endpoints), max(endpoints)
            if low <= 0:
                raise ValueError(f"Nonpositive log-scale endpoint for {metric}")
            pad = max(1.1, (high / low) ** .07)
            ax.set_xlim(low / pad, high * pad)
            log_axis(ax)
    handles, labels = zip(*(a.get_legend_handles_labels() for a in axs[0]))
    fig.legend(sum(handles, []), sum(labels, []), loc="upper center", ncol=4, bbox_to_anchor=(.5, .994),
               handletextpad=.15, columnspacing=1.2)
    fig.text(.5, .921, "Seven alternating rounds. Markers show medians. Whiskers show median absolute deviations.",
             ha="center", fontsize=8, color=DIM)
    export(plt, fig, dest, "bench_overview")


def plot_window(plt, dest, folder, data):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.25))
    fig.subplots_adjust(left=.105, right=.975, bottom=.205, top=.72, wspace=.31)
    for ax, key, title, mean, n in [
            (axes[0], "blocks", "a   Terminal blocks", data["final_ce_delta"], 192),
            (axes[1], "stories", "b   Story probes", data["story_mean"], 256)]:
        values = [float(x["delta_ce"]) for x in read_rows(folder / f"paired_{key}.csv")]
        if len(values) != n or not math.isclose(st.fmean(values), mean, abs_tol=1e-5):
            raise ValueError("配对表和汇总数值不符")
        values.sort()
        ax.scatter(range(1, n+1), values, s=7, c=COLORS[0], linewidths=0, zorder=3)
        ax.axhline(0, color=DIM, linestyle="--", lw=.85)
        ax.axhline(mean, color=COLORS[1], lw=1.2, zorder=4)
        ax.grid(axis="y", color="#D8E1E9", linewidth=.6)
        ax.set_title(title + f"  (n={n})", loc="left")
        ax.set_xlabel(f"Rank within {key}   /   mean {mean:+.5f}")
        ax.locator_params(axis="y", nbins=5)
    axes[0].set_ylabel("Paired CE difference (nats)")
    lo, hi = data["story_ci95"]
    fig.text(.5, .935, "WWWG minus GWWW   /   seed 19", ha="center", fontsize=10.5, weight="bold")
    fig.text(.5, .85, f"Solid line = mean. Dashed line = zero. Paired 95% story bootstrap interval [{lo:+.5f}, {hi:+.5f}].",
             ha="center", color=DIM)
    export(plt, fig, dest, "window_paired")


def build(root):
    root = Path(root)
    folder = root / "artifacts"
    dest = folder / "report"
    dest.mkdir(exist_ok=True, parents=True)
    warnings = []
    runs = load_runs(root, warnings)
    seed_stats, paired = aggregate(runs)
    headline, md1 = seed_tables(dest, runs, seed_stats, paired)
    bench_src = folder / "P0-4" / "summary.json"
    index = window = bench = None
    md0 = "## P0-4　单卡交替测速\n\n未取得完整的单卡测速记录，未填入旧表数据。"
    if bench_src.is_file():
        try:
            md0, index, bench = bench_tables(dest, bench_src)
        except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as e:
            warnings.append(f"P0-4 记录未纳入，{e}")
    win_dir = folder / "P2-pair"
    try:
        md2, window = window_tables(dest, win_dir, runs)
    except (OSError, ValueError, KeyError, TypeError) as e:
        md2 = "## P2　单次全局读取位置\n\n窗口配对记录未通过复核。"
        warnings.append(f"P2 记录未纳入，{e}")
    save(dest / "bench_summary.md", md0)
    save(dest / "window_summary.md", md2)
    figures = []
    try:
        import matplotlib as mpl
        mpl.use("Agg")
        import matplotlib.pyplot as plt
        with mpl.rc_context(STYLE):
            for name, fn, args in [
                    ("train_seeds", plot_seeds, (runs, paired)),
                    ("bench_overview", plot_bench, (index,)),
                    ("window_paired", plot_window, (win_dir, window))]:
                if args[-1] is None:
                    continue
                try:
                    fn(plt, dest, *args)
                    figures.append(name)
                except Exception as e:
                    warnings.append(f"未生成 {name}，{e}")
    except ImportError as e:
        warnings.append(f"未加载图形后端，{e}")
    markdown = "\n\n".join([md0, md1, md2])
    if warnings:
        markdown += "\n\n### 数据与图表核验\n\n" + "\n".join(f"- {w}" for w in warnings)
    result = dict(headline=headline, markdown=markdown, seed_stats=seed_stats, paired=paired, runs=runs,
                  window=window, benchmarks=bench["benchmarks"] if bench else [],
                  figures=figures, warnings=warnings)
    save(dest / "train_statistics.json", json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    print(build(Path(__file__).resolve().parent)["headline"])
