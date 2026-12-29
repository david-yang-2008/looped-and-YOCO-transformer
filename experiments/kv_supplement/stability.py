"""Audit seed 9 training logs and recover two exact batches without model updates.

python stability.py --logs-only --out artifacts/p01_logs
python stability.py --data /path/to/corpus --out artifacts/p01
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import unicodedata

import numpy as np
from run_controls import SEED9, ROOT, read_rows, read_json, write_csv, sha, progress

MODELS = ("std8", "std4", "loop", "loop_norm", "yoco_tied", "yoco",
          "replay", "local_last", "local_first", "local_all")
DISPLAY = ("std8", "std4", "loop", "yoco", "replay")
EVENTS = (1129, 2001)
STEPS = 5000
SEQ = 512
N = 64 * SEQ
VOCAB = 32000
WINDOW = 50


def controls(step):
    return [s for s in range(max(1, step - WINDOW), min(STEPS, step + WINDOW) + 1)
            if s not in EVENTS]


def describe(x, reference):
    a = np.asarray(reference, dtype=float)
    # The midrank uses zero weight for observations above x and half weight for ties.
    return dict(value=float(x), control_median=float(np.median(a)),
                delta_vs_control_median=float(x - np.median(a)),
                control_pct=float(100 * ((a < x).sum() + 0.5 * (a == x).sum()) / a.size))


def read_audit():
    runs = read_rows(SEED9 / "experiments.csv")
    if len(runs) != len(MODELS) or {r["variant"] for r in runs} != set(MODELS):
        raise ValueError("Expected exactly the ten original runs")
    keys = ("train_sha256", "validation_sha256", "tokenizer_sha256")
    identity = {k: runs[0][k] for k in keys}
    for r in runs:
        required = dict(seed=9, steps=STEPS, seq=SEQ, global_batch=N // SEQ,
                        batch=4, accum=16, tokens=N * STEPS, success=True, **identity)
        if any(r[k] != str(v) for k, v in required.items()):
            raise ValueError("Seed 9 group metadata mismatch: " + r["variant"])
    ce = np.full((len(MODELS), STEPS), np.nan)
    grad = np.full_like(ce, np.nan)
    with (SEED9 / "train.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            i = MODELS.index(row["variant"])
            s = int(row["step"])
            if (not 1 <= s <= STEPS or int(row["tokens"]) != N * s
                    or not np.isnan(ce[i, s - 1])):
                raise ValueError(f"Inconsistent or repeated step {i}/{s}")
            ce[i, s - 1] = float(row["train_ce"])
            grad[i, s - 1] = float(row["grad_norm"])
            if not math.isfinite(ce[i, s - 1]) or not math.isfinite(grad[i, s - 1]):
                raise ValueError(f"Non-finite log entry at {i}/{s}")
    if not np.isfinite(ce).all() or not np.isfinite(grad).all() or min(ce.min(), grad.min()) < 0:
        raise ValueError("Missing or invalid log entries")
    for r in runs:
        rate = float((grad[MODELS.index(r["variant"])] > 1).mean())
        if abs(rate - float(r["clip_rate"])) > 1e-10:
            raise ValueError("Clip count inconsistent with experiments.csv")
    return ce, grad, identity


def audit_logs(ce, grad, out):
    clipped = grad > 1
    nclip = clipped.sum(axis=0)
    sync = (np.flatnonzero(nclip == len(MODELS)) + 1).tolist()
    last = int(np.max(np.flatnonzero(nclip), initial=-1)) + 1
    trajectory = [dict(step=s + 1, n_clipped=int(nclip[s]),
                       **{name: float(grad[MODELS.index(name), s]) for name in DISPLAY})
                  for s in range(STEPS)]
    write_csv(out / "gradient_norm.csv", trajectory)
    by_model, rows = [], []
    for i, name in enumerate(MODELS):
        by_model.append(dict(variant=name, median_grad=float(np.median(grad[i])),
                             max_grad=float(grad[i].max()), clips=int(clipped[i].sum()),
                             clips_1_250=int(clipped[i, :250].sum()),
                             clips_after_2001=int(clipped[i, 2001:].sum())))
        for s in EVENTS:
            ctrl = np.asarray(controls(s)) - 1
            row = dict(variant=name, step=s, n_controls=len(ctrl))
            for key, series in (("train_ce", ce[i]), ("grad_norm", grad[i])):
                stat = describe(series[s - 1], series[ctrl])
                row[key] = stat.pop("value")
                row.update({f"{key}_{k}": v for k, v in stat.items()})
                row[key + "_prev"] = float(series[s - 2])
                row[key + "_next"] = float(series[s])
            rows.append(row)
    write_csv(out / "by_variant.csv", by_model)
    write_csv(out / "event_loss_grad.csv", rows)
    events = {}
    for s in EVENTS:
        sub = [r for r in rows if r["step"] == s]
        events[str(s)] = dict(
            input_start=(s - 1) * N, input_stop_exclusive=s * N,
            target_start=(s - 1) * N + 1, target_stop_exclusive=s * N + 1,
            n_clipped=int(nclip[s - 1]), n_clipped_prev=int(nclip[s - 2]),
            n_clipped_next=int(nclip[s]), grad_range=[float(grad[:, s - 1].min()),
                                                      float(grad[:, s - 1].max())],
            median_ce_delta=float(np.median([r["train_ce_delta_vs_control_median"] for r in sub])),
            n_ce_above_median=sum(r["train_ce_delta_vs_control_median"] > 0 for r in sub),
            per_model=sub)
    return dict(n_runs=len(MODELS), n_steps=STEPS, total_clips=int(nclip.sum()),
                early_clips=int(nclip[:250].sum()), sync_after_250=[s for s in sync if s > 250],
                sync_after_1000=[s for s in sync if s > 1000], last_clipped_step=last,
                events=events, by_variant=by_model,
                controls="Each step compared with 50 preceding and 50 following updates. "
                         "Empirical percentile counts ties with half weight. No independence assumed.")


def data_stream(folder, identity):
    path = folder / "train.bin"
    meta = read_json(folder / "meta.json")
    tokpath = ROOT / "DLOPT9" / "training" / "tokenizer.json"
    if (meta["dtype"], meta["eos_id"], meta["vocab_size"]) != ("<u2", 2, VOCAB):
        raise ValueError("Wrong little-endian token stream format")
    if (path.stat().st_size != 2 * meta["train_tokens"] or meta["train_tokens"] <= STEPS * N
            or any(meta[k] != identity[k] for k in ("train_sha256", "tokenizer_sha256"))
            or sha(path) != identity["train_sha256"] or sha(tokpath) != identity["tokenizer_sha256"]):
        raise ValueError("Training data or tokenizer failed seed=9 SHA-256 check")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_buffer(tokpath.read_bytes())
    if tok.id_to_token(2) != "</s>" or tok.get_vocab_size() != VOCAB:
        raise ValueError("Unexpected tokenizer vocabulary")
    return np.memmap(path, dtype="<u2", mode="r"), tok


def token_stats(x):
    counts = np.bincount(x, minlength=VOCAB)
    p = counts[counts > 0].astype(float) / len(x)
    return dict(types=len(p), entropy_nat=float(-(p * np.log(p)).sum()),
                top1_frac=float(p.max()), eos=int(counts[2]),
                byte_fallback_frac=float(counts[3:259].sum() / len(x)))


def full_features(x, texts):
    # 4-grams only within each 512-token input. No token transition across rows.
    a = x.astype(np.uint64).reshape(-1, SEQ)
    four = (a[:, :-3] << 48) | (a[:, 1:-2] << 32) | (a[:, 2:-1] << 16) | a[:, 3:]
    edges = np.flatnonzero(x == 2)
    lengths = np.diff(edges) - 1
    text = "".join(t.replace("</s>", "") for t in texts)
    n = max(len(text), 1)
    return dict(**token_stats(x), duplicate_4gram_frac=1 - np.unique(four).size / four.size,
                median_inner_story_tokens=float(np.median(lengths)) if len(lengths) else None,
                nonascii_frac=sum(not c.isascii() for c in text) / n,
                digit_frac=sum(c.isdigit() for c in text) / n,
                punctuation_frac=sum(unicodedata.category(c).startswith("P") for c in text) / n,
                newlines=text.count("\n"), replacement_chars=text.count("\ufffd"))


def audit_data(data, tok, out):
    features, freq_rows, seq_rows, comparisons, batch_summary = [], [], [], [], {}
    raw_tmp = out / "event_inputs.jsonl.tmp"
    with raw_tmp.open("w", encoding="utf-8") as raw:
        for e, event in enumerate(EVENTS):
            reference = []
            for k, s in enumerate(controls(event) + [event]):
                if k % 25 == 0:
                    progress(41 + 23 * e + k * 0.22, f"审计第 {event} 步与附近 100 批数据 ({k}/100)")
                start = (s - 1) * N
                # The original trainer right-shifts the same N+1 tokens. Inputs and
                # targets include transitions at sequence and microbatch boundaries.
                buf = data[start:start + N + 1]
                x, y = buf[:-1], buf[1:]
                if len(buf) != N + 1 or int(buf.max()) >= VOCAB:
                    raise ValueError(f"Bad token batch at {s}")
                xs = x.reshape(-1, SEQ)
                texts = tok.decode_batch(xs.tolist(), skip_special_tokens=False)
                f = full_features(x, texts)
                features.append(dict(event=event, step=s, is_event=int(s == event), **f))
                if s != event:
                    reference.append(f)
                    continue
                for i, (ids, text) in enumerate(zip(xs, texts)):
                    seq_rows.append(dict(step=s, sequence=i + 1, microbatch=i // 4 + 1,
                                         input_offset=start + i * SEQ, **token_stats(ids)))
                    # One extra token per sequence is sufficient to reconstruct every target.
                    obj = dict(step=s, sequence=i + 1, input_ids=ids.tolist(),
                               final_target=int(y[(i + 1) * SEQ - 1]), text=text)
                    raw.write(json.dumps(obj, ensure_ascii=False) + "\n")
                hist = np.bincount(x, minlength=VOCAB)
                tgt = np.bincount(y, minlength=VOCAB)
                for token in np.argsort(-hist, kind="stable"):
                    if not (hist[token] or tgt[token]):
                        continue
                    freq_rows.append(dict(step=s, token_id=int(token), piece=tok.id_to_token(int(token)),
                                          input_count=int(hist[token]), target_count=int(tgt[token]),
                                          input_frac=float(hist[token] / N), target_frac=float(tgt[token] / N)))
                ranks = {}
                for key, val in f.items():
                    values = [r[key] for r in reference if r[key] is not None]
                    if val is None or not values:
                        continue
                    ranks[key] = describe(val, values)
                    comparisons.append(dict(step=event, metric=key, controls=len(values), **ranks[key]))
                batch_summary[str(s)] = dict(batch_u16le_sha256=hashlib.sha256(buf.tobytes()).hexdigest(),
                                             input=f, target=token_stats(y), contrasts=ranks,
                                             top10=[r for r in freq_rows if r["step"] == event][:10],
                                             outside_control_range=[key for key, stat in ranks.items()
                                                                    if stat["control_pct"] in (0, 100)])
    os.replace(raw_tmp, out / "event_inputs.jsonl")
    write_csv(out / "batch_features.csv", features)
    write_csv(out / "token_distribution.csv", freq_rows)
    write_csv(out / "sequence_features.csv", seq_rows)
    write_csv(out / "batch_contrasts.csv", comparisons)
    return batch_summary


def draw(grad, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.left": False, "axes.spines.right": False,
                         "axes.edgecolor": "#CBD7DD", "axes.labelcolor": "#16354B",
                         "xtick.color": "#476275", "ytick.color": "#476275",
                         "path.simplify": False})
    fig, axes = plt.subplots(len(DISPLAY), 1, sharex=True, figsize=(7.6, 5.7))
    fig.subplots_adjust(left=.11, right=.975, top=.85, bottom=.09, hspace=.27)
    x = np.arange(1, STEPS + 1)
    low = float(grad[[MODELS.index(m) for m in DISPLAY]].min())
    high = float(grad[[MODELS.index(m) for m in DISPLAY]].max())
    log = low > 0
    ticks = [.25, .5, 1, 2, 4, 8, 16, 32, 64] if log else [0, 1, 2, 4, 8]
    lo, hi = (min(low * .92, .25), max(2, high * 1.15))
    ticks = [t for t in ticks if lo <= t <= hi and t not in (.25, 2, 8, 32)]
    navy, teal, rust, slate = "#153550", "#68AEB0", "#B54B19", "#70828D"
    for ax, name in zip(axes, DISPLAY):
        z = grad[MODELS.index(name)]
        if log:
            ax.set_yscale("log", base=2)
        ax.set_xlim(0, STEPS)
        ax.set_ylim(lo, hi)
        ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="both", length=0, pad=3, labelsize=7.5)
        ax.grid(axis="x", color="#E6ECEF", lw=.45)
        ax.axhline(1, lw=.7, color=slate, ls=(0, (4, 3)), zorder=2)
        ax.plot(x, z, color=teal, lw=.35, zorder=1)
        rolling = np.median(np.lib.stride_tricks.sliding_window_view(z, 51), axis=1)
        ax.plot(x[25:-25], rolling, color=navy, lw=1.05, zorder=3)
        ax.text(1.0, .92, name, ha="right", va="top", color=navy, fontsize=9,
                weight="bold", transform=ax.transAxes)
        for s in EVENTS:
            ax.axvline(s, lw=.65, color=rust, alpha=.60, zorder=2)
            ax.plot(s, z[s - 1], "o", ms=3.5, color=rust, zorder=4)
            if ax is axes[0]:
                ax.text(s, 1.04, f"{s:,}", ha="center", va="bottom",
                        color=rust, weight="bold", transform=ax.get_xaxis_transform())
    axes[-1].set_xticks(np.arange(0, STEPS + 1, 500))
    axes[-1].set_xlabel("Optimizer step", labelpad=6)
    title = "Global gradient norm before clipping"
    fig.text(.04, .95, title, color=navy, fontsize=12, weight="bold")
    fig.text(.975, .95, "Seed 9" + ("   /   Log scale" if log else ""),
             color=slate, fontsize=8, ha="right")
    legend = [Line2D([], [], lw=1, color=teal, label="Raw norm"),
              Line2D([], [], lw=1.3, color=navy, label="51-step centered median"),
              Line2D([], [], lw=.95, color=slate, ls="--", label="Clip threshold"),
              Line2D([], [], marker="o", ms=3.5, color=rust, lw=0, label="Audited steps")]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.03, .947), ncol=4,
               frameon=False, labelcolor=navy, columnspacing=2.8)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"gradient_norm.{ext}", dpi=350, facecolor="white")
    plt.close(fig)


def tex_table(info, out):
    ev = info["events"]
    lines = [r"% Seed 9. Requires booktabs, amsmath and Chinese support.",
             r"\begingroup\renewcommand{\tablename}{表}\setlength{\belowcaptionskip}{6pt}",
             r"\begin{table}[htbp]\centering\small",
             r"\caption{两次梯度同步超阈的记录。$g$ 为裁剪前全局范数，$\Delta C$ 为当步训练交叉熵减去邻近 100 步的中位数，单位为 nat/目标。}",
             r"\begin{tabular}{@{}lrrrrrr@{}}\toprule",
             r" & \multicolumn{3}{c}{第 1\,129 步} & \multicolumn{3}{c}{第 2\,001 步}\\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"模型 & $g$ & $C$ & $\Delta C$ & $g$ & $C$ & $\Delta C$ \\\midrule"]
    for i, name in enumerate(MODELS):
        row = [r"\texttt{" + name.replace("_", r"\_") + "}"]
        for s in EVENTS:
            rec = ev[str(s)]["per_model"][i]
            row += [f"{rec['grad_norm']:.3f}", f"{rec['train_ce']:.4f}",
                    f"{rec['train_ce_delta_vs_control_median']:+.4f}"]
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule\end{tabular}", r"\end{table}",
              "相邻参照各取前后 50 步，不含当步。10 组共记录 "
              f"{info['total_clips']} 次裁剪，其中前 250 步有 {info['early_clips']} 次，"
              f"最后一次出现在第 {info['last_clipped_step']} 步。" + r"\par"]
    if info["complete"]:
        lines += [r"\begin{table}[htbp]\centering\small",
                  r"\caption{按原始次序恢复的输入批次。各列依次为当步数值和邻近 100 批的中位数。}",
                  r"\begin{tabular}{@{}lrrrr@{}}\toprule",
                  r" & \multicolumn{2}{c}{第 1\,129 步} & \multicolumn{2}{c}{第 2\,001 步}\\",
                  r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
                  r"指标 & 当步 & 邻近 & 当步 & 邻近 \\\midrule"]
        for key, label, fmt, scale in [
                ("types", "不同 token 数", ".1f", 1), ("eos", "故事结束符数", ".1f", 1),
                ("entropy_nat", "单词元经验熵（nat）", ".3f", 1),
                ("top1_frac", r"最高频词元占比（\%）", ".3f", 100),
                ("duplicate_4gram_frac", r"重复四元组占比（\%）", ".2f", 100),
                ("nonascii_frac", r"非 ASCII 字符占比（\%）", ".3f", 100),
                ("digit_frac", r"数字字符占比（\%）", ".3f", 100),
                ("punctuation_frac", r"标点字符占比（\%）", ".3f", 100)]:
            row = [label]
            for s in EVENTS:
                c = info["batch_features"][str(s)]["contrasts"][key]
                row += [format(scale * c[k], fmt) for k in ("value", "control_median")]
            lines.append(" & ".join(row) + r" \\")
        lines += [r"\bottomrule\end{tabular}", r"\end{table}",
                  r"每批含 64 段长度为 512 的输入。四元组只在每段内生成，按全批去重，重复比例为 $1-\#\mathrm{unique}/(64\times509)$。字符统计剔除故事结束符。"]
    else:
        lines.append("本表只使用原始日志，尚未恢复对应批次文本。")
    lines.append(info["limitation"] + r"\par\endgroup")
    (out / "stability.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(out, folder):
    out.mkdir(exist_ok=True, parents=True)
    progress(1, "核验原始 10 组配置及逐步日志")
    ce, grad, identity = read_audit()
    result = audit_logs(ce, grad, out)
    progress(18, "绘制五种架构裁剪前梯度范数")
    draw(grad, out)
    result.update(seed=9, source_sha256=identity, log_sha256=sha(SEED9 / "train.csv"),
                  complete=folder is not None, batch_features={},
                  limitation="十组模型共享训练流和随机种子。同步超阈与共同批次影响相符，"
                             "但缺少同一更新前权重下更换批次的对照，无法将原因唯一归于数据。")
    if folder is not None:
        progress(35, "核验训练流与分词器的 SHA-256")
        data, tok = data_stream(folder, identity)
        result["batch_features"] = audit_data(data, tok, out)
    s1, s2 = [result["events"][str(s)] for s in EVENTS]
    result["headline"] = (f"1129、2001 步分别有 {s1['n_clipped']}/10、{s2['n_clipped']}/10 组超阈，"
                          f"最后一次裁剪在第 {result['last_clipped_step']} 步。"
                          + ("已按原训练流还原两批样本。" if folder is not None else "仅审计日志，尚缺原始批次。"))
    progress(95, "写入按模型和批次对齐的统计表")
    tex_table(result, out)
    tmp = out / "summary.json.tmp"
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, out / "summary.json")
    progress(100, result["headline"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path)
    source.add_argument("--logs-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.out, args.data)
