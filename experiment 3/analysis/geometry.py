"""Recompute first-order bounds on 64 stories. No model updates and no new selection."""
import csv
from collections import defaultdict
from itertools import combinations
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean
import hashlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LAYERS = "ABCD"
CHOICES = ["none"] + ["".join(x) for x in combinations(LAYERS, 2)] + [LAYERS]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def gradient_sets():
    old = read(ROOT / "code/evidence/gradients.csv")
    yield "task2_replay", 9, [(x["physical"], float(x["norm_first"]),
                               float(x["norm_second"]), float(x["cosine"]))
                              for x in old if x["variant"] == "replay" and x["group"] == "o" and x["physical"] in LAYERS]
    hashes = set()
    for arm in ("R", "W"):
        for seed in (9, 19, 29):
            folder = ROOT / "runs" / f"{arm}_s{seed}"
            final = json.loads((folder / "done.json").read_bytes())
            f = folder / "gradients.csv"
            if hashlib.sha256(f.read_bytes()).hexdigest() != final["files"][f.name]:
                raise ValueError(f"Corrupt gradients: {folder}")
            data = []
            for x in read(f):
                hashes.add(x["stories_sha256"])
                a, b, c = map(float, (x["first"], x["second"], x["cosine"]))
                if not isclose(a*a + b*b - 2*a*b*c, float(x["diff"])**2, rel_tol=5e-5):
                    raise ValueError(f"Inconsistent gradient norms: {folder}")
                data.append((x["layer"], a, b, c))
            yield arm, seed, data
    if len(hashes) != 1:
        raise ValueError("Different diagnostic story sets")


def main():
    details, results = [], []
    for base, seed, gradient in gradient_sets():
        if sorted(x[0] for x in gradient) != list(LAYERS):
            raise ValueError("Expected one pair per layer")
        energy, d = 0., {}
        for layer, a, b, c in gradient:
            if not (a > 0 and b > 0 and -1 <= c <= 1):
                raise ValueError("Invalid gradient statistics")
            energy += a*a + b*b
            # Squared norm in the two-call antisymmetric direction.
            scale = (a-b)**2 / 2
            angle = a*b*(1-c)
            d[layer] = scale + angle
            details.append(dict(base=base, seed=seed, layer=layer, first=a, second=b,
                                ratio=a/b, cosine=c, d_scale=scale, d_angle=angle, d_total=d[layer]))
        sync = energy - sum(d.values())
        for choice in CHOICES:
            gain = sum(d[j] for j in choice if j in LAYERS)
            slope = sqrt(sync + gain)
            results.append(dict(base=base, seed=seed, split=choice,
                                max_first_order_drop_per_epsilon=slope,
                                relative_to_full=slope/sqrt(energy),
                                extra_per_epsilon=slope-sqrt(sync),
                                share_of_missing_squared_norm=gain/sum(d.values())))
    write("gradient_layers.csv", details)
    write("first_order.csv", results)
    series = defaultdict(list)
    for row in results:
        series[(row["base"], row["split"])].append(row["relative_to_full"])
    for base in ("task2_replay", "R", "W"):
        print(base, {choice: f"{mean(series[base, choice]):.2%}" for choice in CHOICES})


if __name__ == "__main__":
    main()
