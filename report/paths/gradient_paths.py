"""Reconstruct KV-path gradient angles from the archived seed-9 probes. Python 3.9+."""
import argparse
import csv
import json
from math import acos, atan2, degrees, isclose, sqrt
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parents[2] / "experiments/kv_reuse_5000"
STEPS = (50, 250, 1000, 2500, 5000)
CROSS = ("q", "o", "ffn")
MODELS = ("loop", "loop_norm", "yoco_tied", "yoco", "replay")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def clip(c):
    if not -1.00001 < c < 1.00001:
        raise ValueError("Inconsistent gradient norms")
    return max(-1., min(1., c))


def angles(row):
    # a = first-use gradient = h + k, b = second-use gradient. All are
    # gradients of the same loss. Capital letters denote vector norms.
    A, H, K = (float(row[f]) for f in ("norm_first", "norm_h4_path", "norm_kv_path"))
    if K == 0:
        if not isclose(A, H, rel_tol=1e-5):
            raise ValueError("A zero bypass should preserve the gradient")
        return 0., 0., 0.
    if not isclose(A*A, H*H + K*K + 2*H*K*float(row["paths_cosine"]), rel_tol=1e-5):
        raise ValueError("Path decomposition identity failed")
    first = degrees(acos(clip((A*A + H*H - K*K) / (2*A*H))))
    if not row["norm_second"]:  # K and V are projected only once in reuse models.
        return first, first, first

    B, r = float(row["norm_second"]), clip(float(row["cosine"]))
    T = sqrt(A*A + B*B + 2*A*B*r)  # norm of a+b
    if not 0 < K < T:
        raise ValueError("Expected a nonzero tied gradient larger than the bypass")
    c = clip((A*A + K*K - H*H) / (2*A*K))  # cos(a,k)
    # u = cos(a+b,k). Only the relative direction of b and k perpendicular
    # to a is unknown. Bound its dot product by Cauchy-Schwarz.
    center = (A + B*r)*c / T
    width = (B/T) * sqrt((1-r*r)*(1-c*c))
    lo, hi = clip(center - width), clip(center + width)

    def turn(u):
        return degrees(atan2(K*sqrt(1-u*u), T - K*u))

    # On [-1,1], turn increases up to K/T and then decreases.
    return first, min(turn(lo), turn(hi)), turn(min(hi, max(lo, K/T)))


def records(data):
    rep = data / "probes/representations"
    cfg = json.loads((rep / "config.json").read_text(encoding="utf-8-sig"))
    if [cfg[k] for k in ("seed", "step", "n_gradient_stories", "targets")] != [9, 5000, 64, 32]:
        raise ValueError("Unexpected probe")
    entries = read(rep / "gradients.csv") + read(rep / "writer_gradients.csv")
    index = {(r["variant"], r["group"], int(r["layer"])): r for r in entries}
    if len(index) != len(entries) or len(entries) != 75:
        raise ValueError("Missing or duplicated gradient rows")
    paths = []
    for model in ("loop", "yoco", "replay"):
        for group in (*CROSS, "k", "v"):
            total = float(index[model, group, 0]["norm_kv_path"]) ** 2
            layers = [index[model, group, i] for i in range(1, 5)]
            if not isclose(total, sum(float(x["norm_kv_path"])**2 for x in layers), rel_tol=1e-5):
                raise ValueError("Layer energies do not match the concatenated vector")
            for x in layers:
                first, low, high = angles(x)
                k = float(x["norm_kv_path"])
                if model == "loop" or (group in CROSS and x["layer"] == "4"):
                    if k != 0:
                        raise ValueError("Unexpected bypass in a structural negative control")
                paths.append(dict(variant=model, physical=x["physical"], group=group,
                                  first_turn_deg=first, tied_min_deg=low, tied_max_deg=high,
                                  kv_squared_share=k*k/total if total else None,
                                  across_round_cos=float(x["cosine"]) if x["cosine"] else None))

    history = read(data / "seed9/gradients.csv")
    by = {(x["variant"], x["group"], int(x["step"]), int(x["layer"])): x for x in history}
    if len(by) != len(history):
        raise ValueError("Duplicate training probe")
    anchors = read(rep / "gradient_anchor8.csv")
    if len(anchors) != 45:
        raise ValueError("Unexpected anchor data")
    for x in anchors:
        y = by[x["variant"], x["group"], 5000, int(x["layer"])]
        if any(abs(float(x[f])-float(y[f])) > 1e-5 for f in ("norm_first", "norm_second", "cosine")):
            raise ValueError("8-story anchor does not match step 5000")
    series = []
    for m in MODELS:
        for group in CROSS:
            for t in STEPS:
                cs = [float(by[m, group, t, i]["cosine"]) for i in range(1, 5)]
                series.append(dict(variant=m, group=group, step=t, A=cs[0], B=cs[1],
                                   C=cs[2], D=cs[3], mean_ABC=mean(cs[:3])))
    return paths, series


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--out", type=Path, help="optional fresh directory for full CSVs")
    args = p.parse_args()
    paths, series = records(args.data)
    print("Seed 9, step 5000, 64 stories. Entries ABCD in degrees.")
    for model in ("yoco", "replay"):
        for g in (*CROSS, "k", "v"):
            rows = [x for x in paths if x["variant"] == model and x["group"] == g]
            first = "  ".join(f"{x['first_turn_deg']:.2f}" for x in rows)
            tied = "  ".join(f"[{x['tied_min_deg']:.2f},{x['tied_max_deg']:.2f}]" for x in rows)
            print(f"{model} {g}  first: {first}  tied: {tied}  D share: {rows[3]['kv_squared_share']:.2%}")
    print("8 stories, arithmetic mean of A/B/C cross-round cosines, steps", STEPS)
    for model in MODELS:
        for g in CROSS:
            vals = [x["mean_ABC"] for x in series if x["variant"] == model and x["group"] == g]
            print(model, g, *(f"{x:.5f}" for x in vals))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        for name, rows in (("angles64.csv", paths), ("history8.csv", series)):
            with (args.out / name).open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    main()
