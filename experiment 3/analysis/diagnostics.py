"""Rebuild the paired CE tables and figure for experiment 3 with Python 3.9+.

Run python diagnostics.py from any directory. The script reads only the 18 run
summaries and their two CSV files. Neither weights nor PyTorch are required.

The primary comparisons at step 5000 are W-C and WS-D on validation blocks
64..255. All CE differences are left minus right (nats per target). The time
course, block counts and leave-one-out checks are retrospective diagnostics.
The 50 repeated measurements on blocks 0..63 are correlated. Sample SDs
describe variation across seeds, never across steps or validation blocks.
"""

import argparse
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
SEEDS = (9, 19, 29)
ARMS = ("R", "W", "C", "S", "WS", "D")
PRIMARY = ("W-C", "WS-D")
INTERACTION = "(WS-W)-(S-R)"
CONTRASTS = PRIMARY + ("W-R", "C-R", "S-R", "WS-W", "D-W", "WS-R", "WS-S", INTERACTION)
STEPS = range(100, 5001, 100)  # excludes the extra probes at 1, 50 and 250
PHASES = [STEPS[i:i + 10] for i in range(0, len(STEPS), 10)]


@dataclass
class Run:
    final: float
    monitor: dict
    blocks: list


def load_runs(root):
    runs = {}
    settings = set()
    for arm in ARMS:
        for seed in SEEDS:
            folder = root / f"{arm}_s{seed}"
            d = json.loads((folder / "done.json").read_text(encoding="utf-8"))
            expected = dict(arm=arm, seed=seed, success=True, steps=5000, seq=512,
                            tokens=163840000, monitor=64, final=192, final_targets=98304)
            if any(d[key] != value for key, value in expected.items()):
                raise ValueError(f"Unexpected run settings in {folder}")
            settings.add(tuple(d[key] for key in (
                "protocol", "gpu", "torch", "precision", "train_sha256", "validation_sha256",
                "batch", "accum", "lr", "weight_decay", "clip")))
            for name in ("metrics.csv", "blocks.csv"):
                if hashlib.sha256((folder / name).read_bytes()).hexdigest() != d["files"][name]:
                    raise ValueError(f"Checksum mismatch for {folder / name}")

            monitor = {}
            with (folder / "metrics.csv").open(encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    step = int(row["step"])
                    if step in STEPS:
                        if step in monitor:
                            raise ValueError(f"Repeated step {step} in {folder}")
                        monitor[step] = float(row["val_ce"])
            if set(monitor) != set(STEPS) or not all(map(math.isfinite, monitor.values())):
                raise ValueError(f"Invalid monitoring series in {folder}")

            blocks = []
            with (folder / "blocks.csv").open(encoding="utf-8", newline="") as stream:
                for i, row in enumerate(csv.DictReader(stream), 64):
                    ids = tuple(int(row[k]) for k in ("block", "first_target", "last_target"))
                    if ids != (i, 512 * i + 1, 512 * (i + 1)):
                        raise ValueError(f"Misaligned validation block {i} in {folder}")
                    blocks.append(float(row["ce"]))
            # The trainer averages CE in batches, so FP32 rounding can differ.
            if len(blocks) != 192 or not math.isclose(mean(blocks), d["final_ce"], abs_tol=5e-6):
                raise ValueError(f"Inconsistent final CE in {folder}")
            runs[arm, seed] = Run(d["final_ce"], monitor, blocks)
    if len(settings) != 1:
        raise ValueError("Training settings differ between runs")
    return runs


def paired(runs, contrast, metric):
    def delta(seed, pair):
        left, right = pair.split("-")
        return metric(runs[left, seed]) - metric(runs[right, seed])

    if contrast == INTERACTION:
        return [delta(s, "WS-W") - delta(s, "S-R") for s in SEEDS]
    return [delta(s, contrast) for s in SEEDS]


def stats(values):
    return {**{f"seed_{s}_delta_ce": v for s, v in zip(SEEDS, values)},
            "mean_delta_ce": mean(values), "sd_delta_ce": stdev(values),
            "negative_seeds": sum(v < 0 for v in values)}


def write_csv(filename, rows):
    with (HERE / filename).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.9f}" if isinstance(v, float) else v for k, v in row.items()})


def summarize(runs):
    endpoints, phases, omissions, counts = [], [], [], []
    curves, finals = {}, {}
    for c in CONTRASTS:
        curve = curves[c] = {t: paired(runs, c, lambda r: r.monitor[t]) for t in STEPS}
        final = finals[c] = paired(runs, c, lambda r: r.final)
        for split, start, stop, values in (("monitor", 0, 63, curve[5000]), ("final", 64, 255, final)):
            endpoints.append(dict(contrast=c, split=split, step=5000, first_block=start,
                                  last_block=stop, **stats(values)))
        for times in PHASES:
            # One mean over ten observations for each seed, then summarize the three means.
            values = [mean(v) for v in zip(*(curve[t] for t in times))]
            phases.append(dict(contrast=c, first_step=times[0], last_step=times[-1],
                               stride=100, steps_per_seed=len(times), **stats(values)))
        for i, s in enumerate(SEEDS):
            remaining = mean(final[:i] + final[i + 1:])
            omissions.append(dict(contrast=c, omitted_seed=s, final_mean_delta_ce=mean(final),
                                  remaining_mean_delta_ce=remaining,
                                  sign_reversed=int(mean(final) * remaining < 0)))
        if c in PRIMARY:
            by_block = [paired(runs, c, lambda r: r.blocks[i]) for i in range(192)]
            # The combined row first averages the three paired deltas *within* each block.
            for label, values in [*zip(SEEDS, zip(*by_block)), ("seed_mean", list(map(mean, by_block)))]:
                counts.append(dict(contrast=c, seed=label, final_blocks=len(values),
                                   left_wins=sum(v < 0 for v in values), ties=sum(v == 0 for v in values),
                                   right_wins=sum(v > 0 for v in values)))
    write_csv("endpoints.csv", endpoints)
    write_csv("monitor_phases.csv", phases)
    write_csv("leave_one_out.csv", omissions)
    write_csv("block_wins.csv", counts)
    return curves, finals


def figure(curves, finals):
    """Draw the two monitored contrasts with a single CE scale and a separate endpoint table."""
    ink, muted, rule = "#102a43", "#455e73", "#d6e0e9"
    colors = {"W-C": "#006d77", "WS-D": "#b54a12"}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="822" '
           'viewBox="0 0 1120 822" role="img" aria-labelledby="title desc">',
           '<title id="title">窗口位置和输出投影位置的配对交叉熵差</title>',
           '<desc id="desc">训练后期，WS 与 D 的监控差距收窄。终评中 W 三次优于 C，WS 仅一次优于 D。</desc>',
           '<rect width="1120" height="822" fill="white"/>',
           '<g font-family="Arial, Microsoft YaHei, Noto Sans CJK SC, PingFang SC, sans-serif">']

    def label(x, y, content, size=18, color=ink, bold=False, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">'
                   f'{escape(content)}</text>')

    def line(x1, y1, x2, y2, color=rule, width=1):
        svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                   f'stroke="{color}" stroke-width="{width}"/>')

    label(42, 49, "训练后期，投影换位的差距收窄，窗口换位仍有差距", 32, ink, True)
    label(42, 86, "监控集 ΔCE（nat / 目标词元）每 100 步记录一次。负值表示左侧模型的交叉熵更低。", 20, muted)
    for x, c, caption in [(44, "W-C", "W − C   窗口位置"), (302, "WS-D", "WS − D   输出投影位置")]:
        line(x, 126, x + 38, 126, colors[c], 5)
        label(x + 51, 133, caption, 20, colors[c], True)
    label(1076, 133, "实线为三种子均值，色带为最小值至最大值", 18, muted, anchor="end")

    def xcoord(step):
        return 108 + (step - 100) * 944 / 4900

    def ycoord(ce):
        return 181 - ce * 1340

    for j in range(6):
        tick = -0.04 * j
        y = ycoord(tick)
        line(108, y, 1052, y, rule if j else "#758a9a", 1 if j else 1.5)
        label(92, y + 6, f"−{abs(tick):.2f}" if j else "0", 18, muted, anchor="end")
    for t in (100, 1000, 2000, 3000, 4000, 5000):
        x = xcoord(t)
        line(x, 449, x, 455, muted)
        label(x, 479, f"{t:,}", 18, muted, anchor="middle")
    label(580, 507, "训练步数", 18, muted, anchor="middle")

    for c in PRIMARY:
        def points(fn, steps):
            return " ".join(f"{xcoord(t):.1f},{ycoord(fn(curves[c][t])):.2f}" for t in steps)

        band = points(min, STEPS) + " " + points(max, reversed(STEPS))
        svg.append(f'<polygon points="{band}" fill="{colors[c]}" fill-opacity=".18"/>')
        svg.append(f'<polyline points="{points(mean, STEPS)}" fill="none" stroke="{colors[c]}" '
                   'stroke-width="3.5" stroke-linejoin="round"/>')
        svg.append(f'<circle cx="1052" cy="{ycoord(mean(curves[c][5000]))}" r="5" fill="{colors[c]}"/>')

    label(42, 549, "第 5,000 步的配对 ΔCE", 24, ink, True)
    label(1076, 548, "同一组权重，监控用第 0–63 块，终评用第 64–255 块", 18, muted, anchor="end")
    svg.append('<rect x="40" y="565" width="1040" height="38" fill="#eaf0f5"/>')
    xs = (59, 185, 397, 534, 671, 808, 941, 1062)
    headers = ("对照", "数据", "种子 9", "种子 19", "种子 29", "均值", "样本 SD", "左侧胜出")
    for j, header in enumerate(headers):
        label(xs[j], 591, header, 18, muted, True, "start" if j < 2 else "end")
    for i, c in enumerate(PRIMARY):
        for k, values in enumerate((curves[c][5000], finals[c])):
            y = 630 + i * 76 + k * 38
            label(xs[0], y, c.replace("-", " − "), 20, colors[c], True)
            label(xs[1], y, ("监控", "终评")[k], 19, ink, bool(k))
            data = [f"{v:+.6f}".replace("-", "−") for v in [*values, mean(values)]]
            data += [f"{stdev(values):.6f}", f"{sum(v < 0 for v in values)} / 3"]
            for j, value in enumerate(data, 2):
                label(xs[j], y, value, 19, ink if k else muted, bool(k), "end")
        line(40, y + 12, 1080, y + 12)
    label(42, 794, "事后诊断仅用于描述训练过程。监控点彼此相关，不能视为独立重复。两项位置预测均以终评为准。", 18, muted)
    svg.append("</g></svg>")
    (HERE / "trajectory.svg").write_bytes(("\n".join(svg) + "\n").encode("utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=HERE.parent / "runs", help="Run directory")
    args = parser.parse_args()
    figure(*summarize(load_runs(args.runs)))
