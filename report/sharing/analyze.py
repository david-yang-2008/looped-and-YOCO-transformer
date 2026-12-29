"""Rebuild report diagnostics from archived CSVs. No PyTorch or weights required."""
import argparse
import csv
from math import acos, degrees, isclose, sqrt
from pathlib import Path
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "experiments/kv_reuse_5000"
REP = BASE / "probes/representations"
STEPS = (50, 250, 1000, 2500, 5000)
MODELS = ("loop", "loop_norm", "yoco", "replay")


def read(f):
    with f.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(out, name, rows):
    with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def metrics(row):
    a, b, c = (float(row[x]) for x in ("norm_first", "norm_second", "cosine"))
    assert a > 0 and b > 0 and -1 <= c <= 1
    ss = a*a + b*b
    norm = sqrt(ss + 2*a*b*c)
    # Project the gradient in the two-copy space onto equal changes.
    retain = norm / sqrt(2*ss)
    # The perpendicular component consists of amplitude and direction differences.
    unequal = (a-b)**2 / (2*ss)
    angular = a*b*(1-c) / ss
    assert isclose(retain**2 + unequal + angular, 1, abs_tol=1e-10)
    first = degrees(acos((a + b*c)/norm))
    second = degrees(acos((b + a*c)/norm))
    assert isclose(first + second, degrees(acos(c)), abs_tol=1e-6)
    return dict(cos=c, ratio=a/b, turn_first=first, turn_second=second,
                retain=retain, unequal_sq=unequal, angular_sq=angular)


def focus(row):
    return row["variant"] in MODELS and row["group"] == "o"


def formal(out):
    fs = BASE / "seed9"
    h = {(r["variant"], int(r["step"]), int(r["layer"])-4): float(r["h_cos"])
         for r in read(fs/"fixed8.csv") if r["variant"] in MODELS
         and int(r["layer"])>4 and int(r["n"]) == 8}
    g = {(r["variant"], int(r["step"]), int(r["layer"])): metrics(r)
         for r in read(fs/"gradients.csv") if focus(r)}
    rows = []
    for model in MODELS:
        for step in STEPS:
            for i in range(5):
                k = model, step, i
                rows.append(dict(model=model, step=step, block="*ABCD"[i],
                                 hidden=h.get(k) if not i else h[k], **g[k]))
    write(out, "history", rows)

    final = [dict(model=r["variant"], block=r["physical"], **metrics(r))
             for r in read(REP/"gradients.csv") if focus(r)]
    assert len(final) == 15
    write(out, "end64", final)
    batch = {(r["variant"], int(r["batch"]), int(r["layer"])): metrics(r)
             for r in read(REP/"gradient_batches.csv") if focus(r)}
    counts = []
    for model in ("loop", "yoco", "replay"):
        for key in ("cos", "retain"):
            values = np.array([[batch[model, b, i][key] for i in range(1,5)]
                               for b in range(1,33)])
            counts.append(dict(model=model, key=key, n=len(values),
                               increasing=int((np.diff(values, axis=1)>0).all(axis=1).sum()),
                               positive=int((values>0).all(axis=1).sum())))
    write(out, "ordering", counts)
    print("Formal data: fixed 8, terminal 64, 32 two-story batches.")


def summarize(out, inputs):
    # Confirm the unperturbed forward passes against an older independent script.
    ref = read(HERE.parent / "stage/reroute.csv")
    results = []
    for model in ("loop", "yoco"):
        standard = sorted((r for r in ref if r["weights"] == r["route"] == model),
                          key=lambda r: int(r["id"]))
        assert [int(r["id"]) for r in standard] == list(range(64))
        original = read(inputs / (model + ".csv"))
        rows = {(r["goal"], float(r["eps"]), r["rule"], int(r["batch"])): r
                for r in original}
        assert len(rows) == len(original) == 128
        for goal in ("ce", "gap"):
            sign = -1 if goal == "ce" else 1
            expected = np.array([float(r["ce"]) if goal == "ce"
                                 else float(r["last4"])-float(r["first4"])
                                 for r in standard]).reshape(16, 4).mean(axis=1)
            for eps in (.004, .008):
                gains, slopes = {}, {}
                for rule in ("tied", "free"):
                    series = [rows[goal, eps, rule, b] for b in range(1, 17)]
                    assert all(r["model"] == model for r in series)
                    def col(name):
                        return np.array([float(r[name]) for r in series])
                    np.testing.assert_allclose(col("start"), expected, atol=5e-6, rtol=0)
                    np.testing.assert_allclose(col("norm"), eps, rtol=1e-4, atol=0)
                    np.testing.assert_allclose(sign*(col("end")-col("start")), col("gain"))
                    gains[rule], slopes[rule] = col("gain"), col("slope")
                a, b = gains["tied"], gains["free"]
                assert (slopes["free"] >= slopes["tied"]).all()
                # Resample whole four-story batches; each batch has its own direction.
                ix = np.random.default_rng(966).integers(0,16,(10000,16))
                lo, hi = np.quantile((b-a)[ix].mean(axis=1), [.025,.975])
                results.append(dict(model=model, goal=goal, eps=eps, start=mean(expected),
                                    tied=mean(a), free=mean(b), ratio=mean(a)/mean(b),
                                    slope_ratio=mean(slopes["tied"])/mean(slopes["free"]),
                                    difference=mean(b-a), lo=lo, hi=hi,
                                    free_larger=int((b>a).sum()), batches=len(b)))
    write(out, "steps", results)
    print("Finite steps: 2 models, 2 goals, 2 budgets. All starts match reroute.csv.")



def follow(out, inputs):
    original = {(r["rule"], int(r["batch"]), r["goal"]): r
                for r in read(inputs / "loop.csv") if float(r["eps"]) == .008}
    obs = read(inputs / "follow.csv")
    assert len(obs) == 32 and len({(r["rule"], r["batch"]) for r in obs}) == 32
    for r in obs:
        key = r["rule"], int(r["batch"])
        assert float(r["eps"]) == .008
        for field, goal, label in (("ce_before", "ce", "start"), ("ce_after", "ce", "end"),
                                   ("gap_before", "gap", "start")):
            assert abs(float(r[field])-float(original[key+(goal,)][label])) < 2e-6
        assert isclose(float(r["gap_after"])-float(r["gap_before"]), float(r["gap_change"]))
    rows = []
    v = {}
    for rule in ("tied", "free"):
        r = sorted((x for x in obs if x["rule"] == rule), key=lambda x: int(x["batch"]))
        assert [int(y["batch"]) for y in r] == list(range(1, 17))
        v[rule] = np.array([float(x["gap_change"]) for x in r])
        avg = {f: mean(float(x[f]) for x in r) for f in ("ce_before", "ce_after", "gap_before", "gap_after")}
        rows.append(dict(rule=rule, **avg, mean_change=mean(v[rule]),
                         negative=int((v[rule]<0).sum()), batches=len(r)))
    write(out, "ce_follow", rows)
    ix = np.random.default_rng(966).integers(0, 16, (10000, 16))
    d = v["tied"]-v["free"]
    lo, hi = np.quantile(d[ix].mean(1), [.025, .975])
    write(out, "ce_paired", [dict(tied_minus_free=mean(d), lo=lo, hi=hi,
                                 tied_closer_to_zero=int((abs(v["tied"])<abs(v["free"])).sum()))])
    print("CE step and original gaps matched in all 16 batches.")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--inputs", type=Path, default=HERE)
    p.add_argument("--formal-only", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    formal(args.out)
    if not args.formal_only:
        summarize(args.out, args.inputs)
        follow(args.out, args.inputs)
