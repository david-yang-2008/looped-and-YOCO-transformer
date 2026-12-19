"""Offline integrity and consistency checks for this data release (Python 3.9+)."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parent
CORE = ("loop", "loop_norm", "yoco_tied", "yoco", "replay")
BENCH = ("std4", "std8") + CORE
WINDOW = ("local_last", "local_first")
SEEDS = (9, 19, 29)
MANIFEST = set()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y, label, tol=1e-10):
    x, y = float(x), float(y)
    check(math.isfinite(x) and math.isclose(x, y, abs_tol=tol, rel_tol=1e-10),
          f"{label}: {x} != {y}")


def verify_files():
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8-sig").splitlines():
        digest, sep, name = line.partition("  ")
        check(sep and re.fullmatch("[0-9a-fA-F]{64}", digest), "Malformed SHA256SUMS entry")
        path = ROOT / name
        check(name not in MANIFEST and name != "SHA256SUMS" and not Path(name).is_absolute()
              and path.resolve().relative_to(ROOT).as_posix() == name, f"Invalid path: {name}")
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
        check(h.hexdigest() == digest.lower(), f"SHA-256 mismatch: {name}")
        MANIFEST.add(name)
    check(Path(__file__).name in MANIFEST, "Verifier missing from SHA256SUMS")
    print(f"OK  SHA-256 verified for {len(MANIFEST)} files")


def source(name):
    check(name in MANIFEST, f"Unlisted input: {name}")
    return ROOT / name


def rows(name):
    with source(name).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def index(name, *fields):
    data = {}
    for row in rows(name):
        key = tuple(row[k] for k in fields)
        check(key not in data, f"Duplicate {key} in {name}")
        data[key] = row
    return data


def verify_runs():
    runs = index("runs.csv", "variant", "seed")
    first = index("seed9/experiments.csv", "variant", "seed")
    expected = {(m, "9") for m in BENCH + WINDOW + ("local_all",)}
    expected.update(itertools.product(CORE, ("19", "29")))
    expected.update((m, "19") for m in WINDOW)
    check(set(runs) == expected, "Unexpected model/seed set")
    original = {m: [] for m in BENCH + WINDOW + ("local_all",)}
    for row in rows("seed9/train.csv"):
        original[row["variant"]].append(row)
    events, blocks = {}, {}
    for (model, seed), record in runs.items():
        name = f"{model}_s{seed}"
        check(int(record["steps"]) == 5000 and int(record["tokens"]) == 163840000, name)
        close(record["final_ppl"], math.exp(float(record["final_ce"])), name + " PPL")
        log = original[model] if seed == "9" else rows(f"runs/{name}/metrics.csv")
        n = 0
        for n, row in enumerate(log, 1):
            check(int(row["step"]) == n and int(row["tokens"]) == n * 32768
                  and all(math.isfinite(float(row[k])) for k in ("train_ce", "grad_norm")),
                  f"Invalid log: {name} row {n}")
            if n in (1129, 2001):
                events[model, seed, str(n)] = float(row["grad_norm"])
        check(n == 5000, f"Incomplete log: {name}")
        if seed == "9":
            reported = first[model, seed]
        else:
            reported = json.loads(source(f"runs/{name}/summary.json").read_bytes())
            data = list(rows(f"runs/{name}/blocks.csv"))
            check([int(r["block"]) for r in data] == list(range(64, 256)), name + " block IDs")
            values = {r["block"]: float(r["ce"]) for r in data}
            # The training evaluator accumulated minibatch losses in FP32.
            close(record["final_ce"], statistics.fmean(values.values()), name + " CE", 5e-6)
            blocks[model, seed] = values
        for field in ("final_ce", "final_ppl", "tokens", "steps"):
            close(record[field], reported[field], name + " " + field)
        check(int(record["final_targets"]) == 98304, name + " target count")
    print("OK  22 runs, 110,000 steps, 12 new evaluations with 192 blocks each")
    return runs, events, blocks


def verify_stats(runs):
    def series(model, metric):
        return [float(runs[model, str(s)]["final_" + metric]) for s in SEEDS]

    def summary(row, values, label):
        check(row["seeds"].split() == ["9", "19", "29"] and int(row["n"]) == 3, label)
        close(row["mean"], statistics.fmean(values), label + " mean")
        close(row["sd"], statistics.stdev(values), label + " sample SD")

    stats = index("summary/train_summary.csv", "model", "metric")
    pairs = index("summary/train_paired.csv", "contrast", "metric")
    names = ("yoco_tied - loop", "yoco - loop_norm", "replay - loop_norm",
             "replay - yoco", "loop_norm - loop", "yoco - yoco_tied")
    check(len(stats) == 10 and len(pairs) == 12, "Unexpected summary size")
    for metric in ("ce", "ppl"):
        for model in CORE:
            summary(stats[model, metric], series(model, metric), model + " " + metric)
        for contrast in names:
            left, right = contrast.split(" - ")
            delta = [a-b for a, b in zip(series(left, metric), series(right, metric))]
            row = pairs[contrast, metric]
            summary(row, delta, contrast + " " + metric)
            for s, d in zip(SEEDS, delta):
                close(row[f"seed_{s}"], d, contrast)
            counts = [sum(x < 0 for x in delta), sum(x > 0 for x in delta), delta.count(0)]
            check([int(row[k]) for k in ("n_negative", "n_positive", "n_equal")] == counts,
                  contrast + " signs")
    wins = [int(pairs["replay - " + m, "ce"]["n_negative"]) for m in ("yoco", "loop_norm")]
    check(wins == [3, 3], "Replay outcomes differ from the report")
    print("OK  Means, sample SDs and paired differences. Replay has lower CE than both comparators in 3/3 seeds")


def verify_controls(events):
    data = index("summary/controls.csv", "model", "seed", "step")
    check(set(data) == set(itertools.product(CORE, ("19", "29"), ("1129", "2001"))),
          "Unexpected intervention IDs")
    for key, row in data.items():
        g = events[key]
        close(row["train_grad"], g, str(key))
        close(row["replay_grad"], g, str(key) + " replay", 1e-3)
        check(g > 1 and max(float(row[k]) for k in ("run_prev", "run_next")) <= 1
              and min(float(row[k]) for k in ("sham_prev", "sham_next")) > 1, str(key))
    print("OK  20/20 controls: both repeat replacements below or at threshold, both shams above")


def verify_timing():
    data = index("benchmark/rounds.csv", "model", "round", "batch")
    check(set(data) == set(itertools.product(BENCH, map(str, range(1, 8)), ("1", "16", "64"))),
          "Unbalanced benchmark")
    for (model, rnd, batch), row in data.items():
        label = f"{model} round {rnd} batch {batch}"
        check(all(0 < float(row[k]) < math.inf for k in ("train_tok_s", "decode_tok_s", "prefill_ms", "peak_mib")),
              label)
        close(row["kv_mib"], int(batch) * (16 if model in ("std8", "loop", "loop_norm") else 8), label)
        close(row["decode_tok_s"], 1000 * int(batch) / float(row["decode_ms_per_step"]), label)
    medians = index("benchmark/benchmarks.csv", "model", "batch")
    repeat = list(rows("benchmark/rounds.csv"))
    for (model, batch), record in medians.items():
        slots = [r for r in repeat if (r["model"], r["batch"]) == (model, batch)]
        for k in ("train_tok_s", "decode_tok_s", "prefill_ms", "decode_peak_mib", "peak_mib"):
            close(record[k], statistics.median(float(r[k]) for r in slots), model + " " + k)
    check(len(medians) == 21, "Benchmark summary count")
    print("OK  147 benchmark rows (7 models x 7 rounds x 3 inference batches) and medians")


def paired_interval(values):
    rng = random.Random(966)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(5000))

    def quantile(p):
        x = p * (len(means) - 1)
        i = int(x)
        return means[i] + (x - i) * (means[i + 1] - means[i])

    return quantile(.025), quantile(.975)


def verify_attention():
    folder = "probes/attention/"
    raw = index(folder + "attention_by_story.csv", "variant", "layer", "story")
    agg = index(folder + "attention.csv", "variant", "layer")
    pairs = index(folder + "attention_paired.csv", "variant", "metric", "contrast")
    stories = sorted({story for _, _, story in raw})
    check(len(stories) == 256 and len(raw) == 8192, "Attention story count")
    for (model, layer), record in agg.items():
        for field in ("far", "contrib_prefix", "delta_ce"):
            values = [float(raw[model, layer, s][field]) for s in stories]
            close(record[field], statistics.fmean(values), model + " L" + layer + " " + field)
    for model in ("loop", "yoco", "std8", "replay"):
        delta = [float(raw[model, "8", s]["delta_ce"]) - float(raw[model, "5", s]["delta_ce"])
                 for s in stories]
        row = pairs[model, "delta_ce", "L8-L5"]
        close(row["mean"], statistics.fmean(delta), model + " paired change")
        check(int(row["n_positive"]) == sum(x > 0 for x in delta), model + " signs")
        for key, bound in zip(("lo", "hi"), paired_interval(delta)):
            close(row[key], bound, model + " paired " + key)
    print("OK  Attention and L8 minus L5 ablation effects across 256 matched stories")


def verify_windows(runs, blocks):
    s = json.loads(source("windows/summary.json").read_text(encoding="utf-8-sig"))
    check(s["success"] and s["seed"] == 19 and s["direction"] == "CE(local_last) - CE(local_first)"
          and s["blocks"] == 192 and s["stories"] == 256, "Window protocol")
    a, b = [float(runs[m, "19"]["final_ce"]) for m in WINDOW]
    close(s["final_ce_delta"], a-b, "Terminal CE delta")
    for unit, name in (("block", "blocks"), ("story", "stories")):
        table = index(f"windows/paired_{name}.csv", unit)
        check(len(table) == s[name], name + " count")
        values = []
        for (key,), row in sorted(table.items()):
            left, right = [float(row[m + "_ce"]) for m in WINDOW]
            if unit == "block":
                for m in WINDOW:
                    close(row[m + "_ce"], blocks[m, "19"][key], "Block " + key)
            else:
                check(re.fullmatch("[a-f0-9]{64}", key), "Invalid story ID")
            close(row["delta_ce"], left-right, name + " direction")
            values.append(left-right)
        close(s[unit + "_mean"], statistics.fmean(values), name + " mean")
        check(s[unit + "_n_negative"] == sum(x < 0 for x in values), name + " signs")
    check(s["bootstrap_seed"] == 966 and s["resamples"] == 5000, "Bootstrap protocol")
    lo, hi = paired_interval(values)
    close(s["story_ci95"][0], lo, "Lower bound")
    close(s["story_ci95"][1], hi, "Upper bound")
    check(s["story_ci_includes_zero"] and lo <= 0 <= hi, "Bootstrap zero crossing")
    print(f"OK  WWWG - GWWW: final CE {a-b:+.6f}, story mean {s['story_mean']:+.6f}, "
          f"paired 95% story interval [{lo:+.6f}, {hi:+.6f}]")


if __name__ == "__main__":
    try:
        verify_files()
        results, gradients, losses = verify_runs()
        verify_stats(results)
        verify_controls(gradients)
        verify_timing()
        verify_attention()
        verify_windows(results, losses)
    except (OSError, ValueError, LookupError, TypeError, ArithmeticError, csv.Error) as exc:
        sys.exit(f"FAIL  {exc}")
