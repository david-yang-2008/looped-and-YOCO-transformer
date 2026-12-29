"""P2 prespecified comparison. CE(local_last) minus CE(local_first), in nats."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics

from run_controls import (Guard, Pause, SEED9, progress, read_json, read_rows, sha,
                          verify_stream, write_csv)
from summarize import bootstrap

DIRECTION = "CE(local_last) - CE(local_first)"


def load(folder, name):
    meta = read_json(folder / "summary.json")
    if meta["model"] != name or meta["seed"] != 19 or not meta["success"]:
        raise ValueError("P2 requires one completed run of each variant at seed=19")
    for f in ("blocks.csv", "stories.csv"):
        if meta["files"][f] != sha(folder / f):
            raise ValueError(f"Unverified P2 input {name}/{f}")
    return meta


def pair(first_set, second_set, key, ids):
    def index(rows):
        table = {str(r[key]): float(r["ce"]) for r in rows}
        if len(rows) != len(ids) or set(table) != set(map(str, ids)):
            raise ValueError(f"Missing, duplicate or unpaired {key}")
        if not all(math.isfinite(v) for v in table.values()):
            raise ValueError("Nonfinite score")
        return table
    a, b = index(first_set), index(second_set)
    return [{key: i, "local_last_ce": a[str(i)], "local_first_ce": b[str(i)],
             "delta_ce": a[str(i)] - b[str(i)]} for i in ids]


def compare(last, first, out, guard, *, fixture=False):
    guard.check(10)
    a = load(last, "local_last")
    b = load(first, "local_first")
    fields = ("steps", "seed", "seq", "global_batch", "batch", "accum", "precision",
              "lr", "weight_decay", "clip", "monitor_blocks", "final_blocks", "stories")
    if any(a[k] != b[k] for k in fields):
        raise ValueError("Mismatched P2 protocol")
    if not fixture:
        for meta in (a, b):
            verify_stream(meta, meta["model"])
        if (a["steps"], a["seq"], a["monitor_blocks"], a["final_blocks"], a["stories"],
            a["global_batch"], a["batch"], a["precision"]) != (5000, 512, 64, 192, 256, 64, 4, "bf16"):
            raise ValueError("Unexpected P2 protocol")
    out.mkdir(exist_ok=True, parents=True)
    progress(10, "配对终评块")
    ids = range(a["monitor_blocks"], a["monitor_blocks"] + a["final_blocks"])
    blocks = pair(read_rows(last / "blocks.csv"), read_rows(first / "blocks.csv"), "block", ids)
    for model, result in (("local_last", a), ("local_first", b)):
        avg = statistics.fmean(r[model + "_ce"] for r in blocks)
        if not math.isclose(avg, result["final_ce"], abs_tol=5e-6, rel_tol=0):
            raise ValueError("Block mean differs from terminal CE")
    write_csv(out / "paired_blocks.csv", blocks)
    progress(45, "按故事哈希配对并重采样")
    stories_a, stories_b = read_rows(last / "stories.csv"), read_rows(first / "stories.csv")
    ids = sorted({r["story"] for r in stories_a})
    if len(ids) != a["stories"]:
        raise ValueError("Missing probe stories")
    if not fixture:
        reference = [r["story"] for r in read_rows(SEED9 / "interventions.csv")
                     if r["variant"] == "local_last" and r["step"] == "5000"]
        if ids != sorted(reference):
            raise ValueError("Different story probe from original report")
    stories = pair(stories_a, stories_b, "story", ids)
    write_csv(out / "paired_stories.csv", stories)
    values = [r["delta_ce"] for r in stories]
    lo, hi = bootstrap(values, 5000)
    guard.check(5)
    result = dict(success=True, seed=19, direction=DIRECTION, blocks=len(blocks), stories=len(ids),
                  final_ce_delta=a["final_ce"] - b["final_ce"],
                  block_mean=statistics.fmean(r["delta_ce"] for r in blocks),
                  block_n_negative=sum(r["delta_ce"] < 0 for r in blocks),
                  story_mean=statistics.fmean(values), story_ci95=[lo, hi],
                  story_ci_includes_zero=lo <= 0 <= hi,
                  story_n_negative=sum(v < 0 for v in values),
                  story_n_positive=sum(v > 0 for v in values),
                  bootstrap_seed=966, resamples=5000, bootstrap_unit="paired story",
                  interval_scope="Model weights fixed. No training-seed uncertainty.",
                  inputs={"local_last": sha(last / "summary.json"),
                          "local_first": sha(first / "summary.json")})
    tmp = out / "summary.json.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, out / "summary.json")
    progress(100, f"ΔCE {result['final_ce_delta']:+.6f}，故事区间 [{lo:+.5f}, {hi:+.5f}]", eta_min=0)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("last", "first", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--stop-file", type=Path)
    a = cli.parse_args()
    try:
        compare(a.last, a.first, a.out, Guard(a.stop_file))
    except Pause as pause:
        progress(0, pause.reason)
        return pause.code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
