"""Story-level paired bootstrap, no token files or models required."""
import argparse
import csv
from pathlib import Path

import numpy as np


def summarize(series):
    """Each row is one story. All contrasts use the same resampled stories."""
    n = len(next(iter(series.values())))
    draws = np.random.default_rng(966).integers(0, n, (10000, n))
    for left, right in (("std8", None), ("loop", None), ("yoco", None),
                        ("yoco", "loop"), ("loop", "std8"), ("yoco", "std8")):
        if left not in series or (right and right not in series):
            continue
        data = series[left] if right is None else series[left] - series[right]
        name = left if right is None else f"{left}-{right}"
        for metric, x in zip(("ce", "first4", "last4", "last4_minus_first4"), data.T):
            lo, hi = np.quantile(x[draws].mean(axis=1), [.025, .975])
            yield dict(comparison=name, metric=metric, n=n, positive=int((x>0).sum()),
                       mean=f"{x.mean():.7f}", lo95=f"{lo:.7f}", hi95=f"{hi:.7f}")


def read_table(path, cut):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if int(r["cut"]) == cut]
    n = 64 if cut in (64, 112) else 256
    if [int(r["id"]) for r in rows] != list(range(n)):
        raise ValueError(f"Expected the same {n} ordered story indices in {path}")
    x = np.array([[float(r[k]) for k in ("ce", "first4", "last4")] for r in rows])
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite score in {path}")
    return np.column_stack([x, x[:, 2]-x[:, 1]])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    p.add_argument("--models", nargs="+", choices=("std8", "loop", "yoco"), default=("std8", "loop", "yoco"))
    p.add_argument("--split", choices=["new", "original", "sensitivity"], default="new")
    args = p.parse_args()
    rows = []
    for cut in ((64, 112) if args.split == "sensitivity" else (96,)):
        series = {name: read_table(args.results / f"{args.split}_{name}.csv", cut)
                  for name in args.models}
        for row in summarize(series):
            if row["metric"] == "last4_minus_first4":
                print(cut, row["comparison"], row["mean"], row["lo95"], row["hi95"])
            rows.append(dict(split=args.split, cut=cut, **row))
    with (args.results / f"summary_{args.split}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
