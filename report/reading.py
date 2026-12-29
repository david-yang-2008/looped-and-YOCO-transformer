"""Paired CE and deletion contrasts for the main text (NumPy, no checkpoints).
Run from the repository root: python report/reading.py --out results/reading
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from stage.contrast import DATA, draws, read, summary, switched


def save(out, name, rows):
    with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def readout(out):
    # Each intervention column stores an increment, not the masked CE.
    fields = ("first4", "last4", "all8", "L4", "L7", "L8", "L5_7")
    records = {m: {} for m in ("std8", "loop_norm", "yoco", "replay")}
    for row in read(DATA / "interventions.csv"):
        if row["variant"] in records:
            part = records[row["variant"]]
            assert row["story"] not in part and int(row["step"]) == 5000
            part[row["story"]] = row

    ids = sorted(records["std8"])
    assert len(ids) == 256 and all(sorted(p) == ids for p in records.values())
    ix = draws(len(ids))
    readings, contrasts, x = [], [], {}
    for model, part in records.items():
        d = {key: np.array([float(part[i][key]) for i in ids])
             for key in ("ce128", *fields)}
        d["normal"] = np.zeros(len(ids))
        d["late_minus_early"] = d["last4"] - d["first4"]
        d["conditional_late"] = d["all8"] - d["first4"]
        d["interaction"] = d["conditional_late"] - d["last4"]
        x[model] = d
        for key, values in d.items():
            readings.append(dict(model=model, metric=key, **summary(values, ix)))

    ref = x["loop_norm"]
    for model in ("replay", "yoco"):
        d = x[model]
        normal = ref["ce128"] - d["ce128"]
        by_mask = {}
        for mask in ("normal", *fields):
            # Positive advantage means the reuse model has a lower loss.
            advantage = (ref["ce128"] + ref[mask]) - (d["ce128"] + d[mask])
            by_mask[mask] = advantage
            for metric, values in (("advantage", advantage),
                                   ("drop_in_advantage", normal - advantage)):
                contrasts.append(dict(model=model, condition=mask, metric=metric,
                                      **summary(values, ix)))
        # Same effect in two coordinate systems, not independent evidence.
        shift = d["late_minus_early"] - ref["late_minus_early"]
        np.testing.assert_allclose(by_mask["first4"] - by_mask["last4"], shift, atol=1e-12)
        contrasts.append(dict(model=model, condition="first4_minus_last4",
                              metric="advantage_difference", **summary(shift, ix)))
    save(out, "sensitivity", readings)
    save(out, "paired", contrasts)
    print("Paired stories:", len(ids), " | identities verified for both routes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    readout(args.out)
    # The frozen-model comparison uses separate 1,000-step checkpoints.
    save(args.out, 'frozen', switched())
