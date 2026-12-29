"""Build P0-2 and P0-3 report fragments from successful diagnostic outputs only."""
import csv
import json
from pathlib import Path
import os

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import colors
from matplotlib.ticker import PercentFormatter, MaxNLocator, FuncFormatter
import numpy as np

INK = "#153550"
GRAY = "#496479"
JADE = "#00766C"
RUST = "#AE4918"
BLUE = "#3568AB"
LILAC = "#835292"
GRID = "#DFE8ED"
STYLES = {"std8": (INK, "s", "-"), "loop": (BLUE, "o", "--"),
          "loop_norm": (LILAC, "^", ":"), "yoco": (JADE, "D", "-"),
          "replay": (RUST, "v", "-.")}
RC = {"font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10,
      "axes.titleweight": "bold", "axes.titlesize": 11, "axes.edgecolor": "#A2B8C4",
      "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK,
      "xtick.color": GRAY, "ytick.color": GRAY, "axes.spines.top": False,
      "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 9,
      "pdf.fonttype": 42, "savefig.facecolor": "white", "axes.axisbelow": True,
      "xtick.labelsize": 9, "ytick.labelsize": 9, "lines.linewidth": 1.8,
      "lines.markersize": 5, "axes.unicode_minus": True}


def lookup(table, **conditions):
    row, = [r for r in table if all(r[k] == v for k, v in conditions.items())]
    return row


def loadcsv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(fig, folder, stem, files):
    try:
        for ext in ("pdf", "png"):
            p = folder / f"probe_{stem}.{ext}"
            tmp = p.with_suffix("." + ext + ".tmp")
            fig.savefig(tmp, format=ext, dpi=320, bbox_inches="tight", pad_inches=.07)
            os.replace(tmp, p)
            files.append(p.name)
    finally:
        plt.close(fig)


def fmt(x, spec=".3f"):
    return "---" if x is None else format(x, spec)


def modelname(s):
    return r"\texttt{" + s.replace("_", r"\_") + "}"


def table(folder, files, stem, caption, headers, rows, note):
    # Fits the source report's 164 mm text block. No new LaTeX packages.
    p = folder / f"probe_{stem}.tex"
    def line(cells):
        return " & ".join(str(x) for x in cells) + r" \\"
    text = [r"\begin{table}[htbp]\centering\small", r"\caption{" + caption + "}",
            r"\label{tab:probe-" + stem.replace("_", "-") + "}",
            r"\setlength{\tabcolsep}{2.5pt}\renewcommand{\arraystretch}{1.12}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l" + "r"*(len(headers)-1) + r"@{}}",
            r"\toprule", line(headers), r"\midrule"]
    for row in rows:
        if row is None:
            text.append(r"\midrule")
            continue
        assert len(row) == len(headers)
        text.append(line(row))
    text += [r"\bottomrule", r"\end{tabular*}\par\smallskip",
             r"\begin{minipage}{\linewidth}\footnotesize " + note + r"\end{minipage}",
             r"\end{table}", ""]
    tmp = p.with_suffix(".tex.tmp")
    tmp.write_text("\n".join(text), encoding="utf-8")
    os.replace(tmp, p)
    files.append(p.name)


def setup(ax, text, layers=False, percent=False):
    ax.set_title(text, loc="left", pad=10)
    ax.grid(axis="y", color=GRID, lw=.8)
    if layers:
        ax.set_xticks(range(1, 9))
        ax.set_xlim(.65, 8.35)
        ax.axvline(4.5, color="#A0B5C0", linestyle=(0, (2, 3)), lw=1)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))


def legend(ax, cols=2):
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=cols, borderaxespad=0,
              handlelength=1.8, handletextpad=.5, columnspacing=1.4)
    # Leave a dedicated line above each panel for the legend.
    ax.set_title(ax.get_title(loc="left"), loc="left", pad=23)


def panels_header(fig, text, footer):
    fig.suptitle(text, x=.005, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.supxlabel(footer, x=.005, ha="left", fontsize=9, color=GRAY)


def attn_plot(d):
    rows = [lookup(d["attention"], variant="yoco", layer=i) for i in range(1, 9)]
    def vals(metric):
        return np.asarray([r[metric] for r in rows])
    x = np.arange(1, 9)
    fig, axes = plt.subplots(2, 2, figsize=(9.3, 6.3), constrained_layout=True)
    for ax, name, series in [
        (axes[0,0], "a   Attention at the start of the input",
         [("first1", "First key", INK), ("first4", "First 4", BLUE), ("first8", "First 8", JADE)]),
        (axes[0,1], "b   Share of the first 96 keys",
         [("far", "Attention", BLUE), ("contrib_prefix", "Weighted value norm", RUST)]),
        (axes[1,0], "c   Relative change under masking",
         [("projected_change", "Local projection", JADE), ("last_norm_change", "Final state", RUST)])]:
        setup(ax, name, layers=True, percent=True)
        for j, (metric, label, color) in enumerate(series):
            ax.plot(x, vals(metric), color=color, marker="os^"[j], ls=("-", "--", "-.")[j], label=label)
        if ax is axes[1,0] and min(np.min(vals(k)) for k, _, _ in series) > 0:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100*y:g}%"))
            name += " (log scale)"
            ax.set_title(name, loc="left")
        else:
            ax.set_ylim(bottom=0)
        legend(ax, len(series))
    a = axes[1,1]
    setup(a, "d   Change in predictive loss", layers=True)
    a.axhline(0, color=GRAY, lw=1)
    for i, row in enumerate(rows, 1):
        c = JADE if i == 5 else RUST if i == 8 else INK
        a.vlines(i, row["delta_lo"], row["delta_hi"], color=c, lw=1.5)
        a.plot([i, i], [row["delta_lo"], row["delta_hi"]], marker="_", ls="", ms=8, color=c)
        a.plot(i, row["delta_ce"], marker="o", color=c, ms=6)
    a.set_ylabel("Masked CE minus CE (nat)")
    for ax in axes[1]:
        ax.set_xlabel("Call")
    panels_header(fig, "Prefix attention and the effect of masking in yoco",
                  f"{d['n_stories']} stories, final 32 queries. Bars show 95% story bootstrap intervals. "
                  "The dotted line separates the two passes.")
    return fig


def values_plot(rows):
    fig, axes = plt.subplots(3, 1, figsize=(8.8, 6.2), sharex=True, constrained_layout=True)
    for ax, layer, label in zip(axes, (4, 5, 8), ("a   Shared value norms at the first D call",
                                     "b   Call 5", "c   Call 8")):
        r = sorted([x for x in rows if x["variant"] == "yoco" and int(x["layer"]) == layer],
                   key=lambda x: int(x["position"]))
        def vals(k):
            return np.array([float(item[k]) for item in r])
        x = vals("position") + 1
        setup(ax, label, percent=layer != 4)
        if layer == 4:
            ax.plot(x, vals("v_p50"), color=JADE, label="Median")
            ax.fill_between(x, vals("v_p05"), vals("v_p95"), color="#BDDCD9", alpha=.75,
                            label="5th to 95th percentile")
            ax.set_ylabel("Value norm")
        else:
            ax.plot(x, vals("attn"), color=BLUE, label="Attention")
            ax.plot(x, vals("contrib"), color=RUST, ls="--", label="Weighted value norm")
            ax.set_ylabel("Key share")
        ax.set_ylim(bottom=0)
        ax.axvline(96.5, color=GRAY, lw=1, ls=":")
        ax.set_xscale("log")
        ax.set_xlim(.97, 162)
        ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 96, 159], labels=["1","2","4","8","16","32","64","96","159"])
        ax.minorticks_off()
        legend(ax)
    axes[-1].set_xlabel("Key position in input (one-based, log scale)")
    panels_header(fig, "Which keys carry attention and value magnitude in yoco?",
                  "Value percentiles pool stories and heads. Panels b and c average over the final 32 queries. The dotted line ends the prefix.")
    return fig


def state_plot(d):
    fig, axes = plt.subplots(2, 2, figsize=(9.3, 6.2), constrained_layout=True)
    for ax, key, label in zip(axes.flat, ("rms", "max_abs", "outlier_frac", "effective_rank"),
                              ("a   Hidden-state RMS", "b   Peak absolute activation",
                               "c   Elements above 6 times token RMS", "d   Effective rank")):
        rank = key == "effective_rank"
        setup(ax, label, layers=not rank, percent=key == "outlier_frac")
        for m, (color, marker, ls) in STYLES.items():
            if rank:
                vals = [lookup(d["ranks"], variant=m, matrix=k)[key] for k in ("H4", "H8", "K_D", "V_D")]
                x = np.arange(4) + (list(STYLES).index(m)-2)*.09
                ax.set_xticks(range(4), ("H4", "H8", r"$K_D$", r"$V_D$"))
                ax.set_xlim(-.4, 3.4)
            else:
                vals = [lookup(d["activations"], variant=m, layer=i)[key] for i in range(1, 9)]
                x = np.arange(1, 9)
            ax.plot(x, vals, color=color, marker=marker, ls="" if rank else ls, label=m,
                    lw=1.6, ms=6 if rank else 4.8, alpha=.95)
        if key != "outlier_frac" or max(ax.get_ylim()) > 0:
            ax.set_ylim(bottom=0)
        if key == "outlier_frac":
            ax.set_xlabel("Call")
    axes[0,0].legend(ncol=3, loc="lower left", bbox_to_anchor=(0,1), borderaxespad=0,
                      columnspacing=1.1, handlelength=1.8)
    axes[0,0].set_title("a   Hidden-state RMS", loc="left", pad=39)
    panels_header(fig, "Hidden-state scales and spectral concentration",
                  f"Panels a-c use the final 32 queries per story. Panel d uses all 159 positions in {d['n_stories']} stories, without centering.")
    return fig


def spectrum_plot(rows):
    fig, axes = plt.subplots(2, 2, figsize=(9.3, 6.1), sharex=True, sharey=True, constrained_layout=True)
    for ax, key, label in zip(axes.flat, ("H4", "H8", "K_D", "V_D"),
                              ("a   Hidden states after call 4", "b   Hidden states after call 8",
                               "c   First-pass D keys after RoPE", "d   First-pass D values")):
        setup(ax, label)
        for m, (color, marker, ls) in STYLES.items():
            r = sorted([x for x in rows if x["variant"] == m and x["matrix"] == key],
                       key=lambda x: int(x["index"]))
            indices = np.array([int(x["index"]) for x in r])
            ratios = np.array([float(x["relative"]) for x in r])
            ax.plot(indices, np.ma.masked_less_equal(ratios, 0), label=m, color=color, ls=ls,
                    marker=marker, markevery=max(1, len(r)//8), ms=3, lw=1.3)
        ax.set_yscale("log")
        ax.set_xscale("log")
        ax.set_xlim(1, max(indices))
        if max(indices) == 512:
            ax.set_xticks([1, 4, 16, 64, 256, 512], labels=["1", "4", "16", "64", "256", "512"])
    for a in axes[1]:
        a.set_xlabel("Singular-value index")
    for a in axes[:,0]:
        a.set_ylabel(r"$\sigma_i / \sigma_1$")
    axes[0,0].legend(ncol=3, loc="lower left", bbox_to_anchor=(0,1), borderaxespad=0,
                      columnspacing=1.1, handlelength=1.8)
    axes[0,0].set_title("a   Hidden states after call 4", loc="left", pad=39)
    panels_header(fig, "Singular spectra of pooled hidden states and cached keys and values",
                  "Each curve is normalized by its own leading singular value. Both axes use a log scale. Zero singular values are omitted.")
    return fig


def gradient_plot(d):
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 5.7), constrained_layout=True,
                             gridspec_kw={"width_ratios":[3, 3, 2.25]})
    models = ("loop", "yoco", "replay")
    ylabels = [f"{m}   {k}" if k == "A" else k for m in models for k in "ABCD"]
    for ax, field, title in zip(axes, ("cosine", "norm_ratio", "kv_to_first"),
                               ("a   Gradient cosine", "b   Norm ratio, pass 1 / 2", "c   KV path / total")):
        kv = field == "kv_to_first"
        source = d["writer_gradients"] if kv else d["gradients"]
        groups = ("k", "v") if kv else ("q", "o", "ffn")
        data = np.asarray([[lookup(source, variant=m, layer=i, group=group)[field]
                            for group in groups] for m in models for i in range(1, 5)], dtype=float)
        if field == "cosine":
            cmap = colors.LinearSegmentedColormap.from_list("signed", [RUST, "#F7F9FB", JADE])
            limit = max(.01, float(np.nanmax(np.abs(data))))
            norm = colors.Normalize(vmin=-limit, vmax=limit)
        else:
            cmap = colors.LinearSegmentedColormap.from_list("strength", ["#F3F7FA", "#A5C9D9", INK])
            norm = colors.Normalize(vmin=0, vmax=max(.01, float(np.nanmax(data))))
        # Vector cells, including in the PDF, with the first group at the top.
        ax.pcolormesh(np.arange(len(groups)+1)-.5, np.arange(len(data)+1)-.5,
                      data, cmap=cmap, norm=norm, shading="flat", rasterized=False)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", pad=12)
        ax.set_xticks(range(len(groups)), labels=[g.upper() for g in groups])
        ax.xaxis.tick_top()
        ax.set_yticks(range(12), labels=ylabels if ax is axes[0] else list("ABCD")*3)
        ax.tick_params(length=0, pad=6, colors=INK)
        for a in ax.spines.values():
            a.set_visible(False)
        for i in [3.5, 7.5]:
            ax.axhline(i, color="white", lw=3)
        for (i, j), x in np.ndenumerate(data):
            shade = cmap(norm(x))
            text = (format(x, ".3f") if field == "cosine" else format(x, ".3g")) if np.isfinite(x) else "n/a"
            if text == "-0.000":
                text = "0.000"
            ax.text(j, i, text, ha="center", va="center", size=9.5,
                    color=INK if sum(a*b for a,b in zip(shade,(.21,.72,.07)))>.58 else "white")
    panels_header(fig, f"Gradients at the two uses of each physical layer, {d['n_gradient_stories']} stories",
                  "Panels a and b use the mean gradients. Panel c compares the shared-cache path norm with the total first-pass gradient norm.")
    return fig


def attention_tables(d, folder, files):
    a = d["attention"]
    if d.get("story_starts"):
        sample = []
        for variant in ("std8", "loop", "yoco", "replay"):
            for i in (5, 8):
                head = lookup(d["story_starts"], variant=variant, layer=i)
                tail = lookup(a, variant=variant, layer=i)
                sample.append([modelname(variant) if i==5 else "", f"L{i}",
                               *(fmt(100*row[field], ".2f") for field in ("first1", "first4", "first8")
                                 for row in (head, tail))])
        table(folder, files, "story_starts", "同一批故事开头与末尾窗口的起始注意力对照",
              ["模型","调用","首窗 1","尾窗 1","首窗 4","尾窗 4","首窗 8","尾窗 8"], sample,
              r"各列为窗口内前 1、4 或 8 个键的注意力百分比。每篇故事分别取最前与最后 160 个 token，"
              r"输入窗口前 159 个 token，统计最后 32 个查询。首窗从故事开头起算，尾窗延续原报告。"
              r"两个窗口的原文位置、上下文和预测目标可能不同，差值不能解释为移动同一词的因果效应。")
    rows = []
    for i in range(1,9):
        r = lookup(a, variant="yoco", layer=i)
        rows.append([f"L{i}", *(fmt(100*r[k], ".2f") for k in
                      ("first1","first4","first8","far","contrib_prefix","contrib_near")),
                     fmt(r["delta_ce"], "+.5f")])
    table(folder, files, "attention", "yoco 各次调用的起始位置注意力、加权范数占比与遮挡效应",
          ["调用", "前 1", "前 4", "前 8", "前 96", "前缀贡献", "近文贡献", r"$\Delta$CE"], rows,
          r"前六列数值以百分比计。前缀为键 0--95，贡献按每个头、每次查询的 "
          r"$\sum_j a_{tj}\lVert V_j\rVert_2$ 在可见键内归一化，忽略向量抵消。"
          r"$\Delta$CE 为末 32 次查询遮掉前缀后 CE 的变化，单位为 nat。")
    rows = []
    for m in ("std8", "loop", "yoco", "replay"):
        a5, a8 = [lookup(a, variant=m, layer=i) for i in (5,8)]
        pair = lookup(d["attention_paired"], variant=m, metric="delta_ce")
        rows.append([modelname(m), fmt(100*a5["far"], ".2f"), fmt(100*a8["far"], ".2f"),
                     fmt(a5["delta_ce"], "+.5f"), fmt(a8["delta_ce"], "+.5f"),
                     fmt(pair["mean"], "+.5f"), f"[{pair['lo']:+.5f}, {pair['hi']:+.5f}]"])
    table(folder, files, "contrasts", "第 5 次与第 8 次调用的前缀读取对比",
          ["模型", r"$F_5$", r"$F_8$", r"$\Delta_5$", r"$\Delta_8$", r"$D$", r"95\% 区间"], rows,
          r"$F_i$ 为前 96 个键的注意力百分比，$\Delta_i$ 为遮挡增量（nat）。"
          r"对每篇故事计算 $D=\Delta_8-\Delta_5$，再按故事配对重抽样 5\,000 次。"
          r"区间只反映给定权重下的故事抽样不确定性。")
    rows = []
    for i in (5, 8):
        r = lookup(a, variant="yoco", layer=i)
        rows.append([f"L{i}", *(fmt(r[k], "+.5f") for k in
                      ("mask_first1","mask_first4","mask_first8","delta_ce")),
                     fmt(100*r["projected_change"], ".2f"), fmt(100*r["last_norm_change"], ".2f"),
                     fmt(r["kl"], ".5f")])
    table(folder, files, "ablation", "yoco 的短前缀与长前缀遮挡，以及输出传播",
          ["调用", "遮 1", "遮 4", "遮 8", "遮 96", "局部变化", "末层变化", "KL"], rows,
          r"前四列为各自独立遮挡的 CE 增量（nat）。遮 96 后，局部变化为注意力经 $W_O$ 投影的"
          r"改变量相对输入残差的 Frobenius 范数比，末层变化相对未遮挡的末层归一化输出，两列均为百分比。"
          r"KL 从原预测分布到遮挡后分布，以 nat 计。")


def state_tables(d, folder, files):
    rows = []
    for m in STYLES:
        a, b = [lookup(d["activations"], variant=m, layer=i) for i in (4,8)]
        rows.append([modelname(m), fmt(a["rms"]), fmt(b["rms"]), fmt(b["rms_ratio_to_first"]),
                     fmt(a["max_abs"]), fmt(b["max_abs"]),
                     fmt(1e6*a["outlier_frac"], ".1f"), fmt(1e6*b["outlier_frac"], ".1f")])
    table(folder, files, "activations", "第 4 与第 8 次调用的输出激活尺度",
          ["模型", r"RMS$_4$", r"RMS$_8$", "比值", r"峰值$_4$", r"峰值$_8$", r"异常$_4$", r"异常$_8$"], rows,
          r"仅使用末 32 个查询。比值为 RMS$_8$/RMS$_4$，峰值为最大绝对值。"
          r"异常列为每百万个标量中，绝对值超过该 token 隐向量均方根 6 倍的个数。")
    rows = []
    for m in STYLES:
        row = [modelname(m)]
        for k in ("H4","H8","K_D","V_D"):
            obj = lookup(d["ranks"], variant=m, matrix=k)
            row += [fmt(obj["effective_rank"], ".1f"),fmt(obj["centered_rank"], ".1f")]
        rows.append(row)
    table(folder, files, "ranks", "隐状态、第一轮 D 键值矩阵的有效秩",
          ["模型", r"$H_4$", r"$H_4^c$", r"$H_8$", r"$H_8^c$",
           r"$K_D$", r"$K_D^c$", r"$V_D$", r"$V_D^c$"], rows,
          r"以所有故事的 159 个输入位置为行，拼接各头。键已应用 RoPE。上标 $c$ 表示按列去均值。"
          r"设 $p_i=\sigma_i/\sum_j\sigma_j$，有效秩为 $\exp(-\sum_i p_i\log p_i)$。")
    for writer in (False, True):
        rows = []
        for m in ("loop","yoco","replay"):
            if rows:
                rows.append(None)
            for i in range(1,5):
                row = [modelname(m) if i == 1 else "", "ABCD"[i-1]]
                source = d["writer_gradients"] if writer else d["gradients"]
                for group in (("k","v") if writer else ("q","o","ffn")):
                    r = lookup(source, variant=m, layer=i, group=group)
                    if writer:
                        row += [fmt(r[k], ".3g") for k in ("norm_h4_path","norm_kv_path","kv_to_first")]
                    else:
                        row += [fmt(r["cosine"], ".4f"), fmt(r["norm_ratio"], ".3f")]
                rows.append(row)
        if writer:
            table(folder, files, "writers", "首轮键值投影的梯度从哪条路径回传",
                  ["模型","层",r"$K:H_4$",r"$K:\mathrm{KV}$",r"$R_K$",
                   r"$V:H_4$",r"$V:\mathrm{KV}$",r"$R_V$"], rows,
                  r"对首轮的键或值投影权重，前两列分别为沿 $H_4$ 和直接沿共享 KV 回传的均值梯度范数。"
                  r"$R$ 为后一路径范数除以该权重首轮总梯度范数。两条路径可能抵消，比值可超过 1。"
                  r"loop 在第二轮重算 KV，没有直接共享路径。")
        else:
            table(folder, files, "gradients", "64 篇故事上的分层梯度余弦与范数比",
                  ["模型","层",r"$\rho_Q$",r"$R_Q$",r"$\rho_O$",r"$R_O$",r"$\rho_{\rm FFN}$",r"$R_{\rm FFN}$"], rows,
                  r"在第 5\,000 步固定权重，用同一终损失分解两次调用的梯度。"
                  r"$\rho$ 为两轮均值梯度的余弦，$R=\lVert g_1\rVert_2/\lVert g_2\rVert_2$。"
                  r"FFN 拼接三个投影的梯度后再计算。")


def interval(r, key, lo, hi):
    tag = "区间含零" if r[lo] <= 0 <= r[hi] else "区间不含零"
    return f"{r[key]:+.5f}，95% 区间 [{r[lo]:+.5f}, {r[hi]:+.5f}]（{tag}）"


def attention_text(d):
    a, b = [lookup(d["attention"], variant="yoco", layer=i) for i in (5, 8)]
    chunks = ["### P0-2　同一份 KV，预测为何对两次读取的反应不同？", d["headline"]]
    chunks.append(f"在 `yoco` 中，单独遮挡前 96 个键造成的 CE 增量（nat）在 L5 为 "
                  f"{interval(a,'delta_ce','delta_lo','delta_hi')}，在 L8 为 "
                  f"{interval(b,'delta_ce','delta_lo','delta_hi')}。{d['findings'][3]}")
    chunks.append(f"**起始位置是否吸收了大量注意力？** {d['findings'][1]} "
                  f"L5 前 8 位共占 {a['first8']:.2%}，紧邻的后 8 位占 {a['next8']:.2%}。"
                  f"L8 相应为 {b['first8']:.2%} 和 {b['next8']:.2%}。"
                  f"仅遮挡前 8 位时，L8 减 L5 的差为 "
                  f"{interval(lookup(d['attention_paired'],variant='yoco',metric='mask_first8'),'mean','lo','hi')} nat。"
                  "短、长前缀遮挡都会改变剩余注意力的归一化，效应不能逐段相加。")
    if d.get("story_starts"):
        s = d["start_control"]
        lines = []
        for i, orig in ((5,a), (8,b)):
            head = lookup(d["story_starts"], variant="yoco", layer=i)
            f = "first8_start_minus_tail"
            lines.append(f"L{i} 的真实开头窗口前 1、4、8 位分别获得 {head['first1']:.2%}、"
                         f"{head['first4']:.2%}、{head['first8']:.2%} 的注意力。"
                         f"前 8 位占比相对原末尾窗口（{orig['first8']:.2%}）相差 "
                         f"{100*head[f]:+.2f} 个百分点，故事级配对 95% 区间 "
                         f"[{100*head[f+'_lo']:+.2f}, {100*head[f+'_hi']:+.2f}]。")
        chunks.append("**同一批故事的真实开头。** 单独取每篇的前 160 个 token，保持原报告的故事顺序和键查询规则。"
                      + "".join(lines)
                      + f"两窗口完全相同的故事有 {s['n_identical']} 篇，预测目标位置至少部分重叠的有 "
                      f"{s['n_overlapping_targets']} 篇。两窗口中的词序、上下文与预测目标可同时变化，"
                      "比较只能说明对窗口选取的敏感性。遮挡效应仍以原末尾窗口为准。"
                      "四个模型全部八次调用的结果见 `P0-2/story_starts.csv`。")
    chunks.append(f"**范数和方向各起什么作用？** {d['findings'][0]} "
                  "把前缀内向量和的范数除以各项范数之和，数值越小表示方向抵消越多。"
                  f"L5 和 L8 这一比值分别为 {a['prefix_coherence']:.3f} 和 {b['prefix_coherence']:.3f}。"
                  "即使值向量相同，两组查询选中的键、各头求和的方向和输出投影仍可不同。")
    chunks.append(f"**遮挡如何传到预测端？** {d['findings'][2]} "
                  "局部变化与末层变化的分母不同。L5 之后还剩三次调用，L8 之后直接进入最终归一化与词表投影。"
                  "这些观察可定位差异出现的环节，但无法单独识别后续调用是否主动补偿。")
    controls = []
    for m in ("std8","loop","replay"):
        r = lookup(d["attention_paired"], variant=m, metric="delta_ce")
        controls.append(f"`{m}` 为 {interval(r,'mean','lo','hi')}")
    chunks.append("同样的 L8 减 L5 遮挡增量对比（nat）在 " + "，在 ".join(controls)
                  + "。这些是模型内部的配对差，跨模型比较需要另做配对。")
    return chunks


def states_text(d):
    chunks = ["### P0-3　表示尺度、有效秩与两轮梯度", d["headline"]]
    folds = [r["relative_l2"] for r in d["norm_parameters"] if r["variant"]=="loop_norm"]
    chunks.append(f"**尺度与归一化。** {d['findings'][0]} "
                  f"`loop_norm` 的四个物理层各有两处独立缩放，额外参数为 4 × 2 × 512 = 4,096。"
                  f"八对缩放向量的相对差 ‖γ₂−γ₁‖₂/‖γ₁‖₂ 介于 {min(folds):.3%} 和 {max(folds):.3%} 之间。")
    chunks.append(f"**谱集中度。** {d['findings'][1]} "
                  "同一层不同样本的低维子空间可能互不重合，汇总矩阵会把这些方向合并。"
                  "建议同时检查去均值后的有效秩和完整奇异值曲线。")
    descriptions = []
    for m in ("loop","yoco","replay"):
        matched = [r for r in d["gradients"] if r["variant"]==m and r["layer"]>0 and r["cosine"] is not None]
        neg = [r["physical"]+"-"+r["group"].upper() for r in matched if r["cosine"]<0]
        descriptions.append(f"`{m}` 有 {len(neg)}/{len(matched)} 项为负" + ("（" + "、".join(neg) + "）" if neg else ""))
    chunks.append("**梯度是否冲突？** 对每个物理层的 Q、O、FFN 分别计算两轮均值梯度的余弦。"
                  + "，".join(descriptions) + "。汇总余弦可能掩盖局部分歧。"
                  "单个小批次的负余弦比例和 64 篇均值梯度的方向回答不同问题。")
    chunks.append(f"**写入与读取。** {d['findings'][2]} "
                  "在第二轮重算 KV 的 `loop` 中，共享旁路梯度应为零。"
                  "`yoco` 只有 D 的 KV 受第二轮直接读取，`replay` 的四组 KV 都能由第二轮直接读取。"
                  "上游层仍可通过后续写入间接影响共享 KV，不能把早层的旁路梯度一概当作该层 KV 被直接读取。")
    return chunks


def build(root):
    base = Path(root) / "artifacts"
    folder = base / "report"
    folder.mkdir(exist_ok=True, parents=True)
    files, sections, headlines = [], [], []
    with plt.rc_context(RC):
        for phase in ("P0-2","P0-3"):
            src = base / phase
            path = src / "summary.json"
            if not path.is_file():
                sections.append(f"### {phase}　暂无完整输出\n\n尚未生成该探针的完整结果，本节保留为空。")
                continue
            d = json.loads(path.read_text(encoding="utf-8-sig"))
            if not d.get("attention" if phase == "P0-2" else "activations"):
                sections.append(f"### {phase}　未找到有效的探针表格。")
                continue
            headlines.append(d["headline"])
            if phase == "P0-2":
                attention_tables(d, folder, files)
                save(attn_plot(d), folder, "attention", files)
                if (src / "value_positions.csv").is_file():
                    save(values_plot(loadcsv(src / "value_positions.csv")), folder, "values", files)
                sections.extend(attention_text(d))
            else:
                state_tables(d, folder, files)
                save(state_plot(d), folder, "states", files)
                save(gradient_plot(d), folder, "gradients", files)
                if (src / "spectra.csv").is_file():
                    save(spectrum_plot(loadcsv(src / "spectra.csv")), folder, "spectra", files)
                sections.extend(states_text(d))
            sections.append(f"**统计口径**　seed={d['seed']}，step={d['step']}，"
                            f"{d['precision']}，{d['device']}，PyTorch {d['torch_version']}。"
                            f"{d['n_stories']} 篇故事与原报告按故事 ID 和顺序核对。")
            sections.append("\n".join("- " + item for item in d["definitions"]))
    return dict(headline=" ".join(headlines) if headlines else "暂无完整机制探针结果。",
                markdown="\n\n".join(sections), files=files)


if __name__ == "__main__":
    print(json.dumps(build(Path(__file__).resolve().parent), ensure_ascii=False, indent=2))
