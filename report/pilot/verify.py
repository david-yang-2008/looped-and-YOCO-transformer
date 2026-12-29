"""Reproduce the pilot tables from anonymized story summaries. No model is loaded."""
import csv
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
N = 256


def read(stem):
    with (BASE / (stem + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def column(rows, key):
    a = np.array([float(r[key]) for r in rows])
    if not np.isfinite(a).all():
        raise ValueError("Non-finite number in " + key)
    return a


def check(label, values, expected, decimals):
    """Check a reported value at its printed precision."""
    a = np.atleast_1d(values)
    np.testing.assert_allclose(a, np.atleast_1d(expected), rtol=0, atol=0.50001 * 10 ** -decimals,
                               err_msg=label)
    print(label, *[f"{v:.{decimals}f}" for v in a])


def estimates(total, count, draws):
    """Resample stories jointly. Recompute the target-weighted mean in each draw."""
    sample = total[draws].sum(1) / count[draws].sum(1)
    return np.r_[total.sum() / count.sum(), np.quantile(sample, [.025, .975])]


def masks():
    rows = read("masks")
    keys = [(r["model"], int(r["story"]), int(r["block"])) for r in rows]
    models = ("standard", "loop", "yoco")
    expected = {(m, s, b) for m in models for s in range(1, N+1) for b in range(1, 5)}
    if set(keys) != expected or len(rows) != len(expected):
        raise ValueError("Unpaired mask data")
    weights = np.random.default_rng(966).multinomial(N, [1/N] * N, size=5000) / N

    def ci(a):
        return np.r_[a.mean(), np.quantile(weights @ a, [.025, .975])]

    ref = {
        "standard": [.220, -.110, .128, .081],
        "loop": [-.032, .431, 1.951, 4.656],
        "yoco": [-.090, .776, 1.443, 4.170],
    }
    gaps = {}
    for m in models:
        block_rows = sorted((r for r in rows if r["model"] == m),
                            key=lambda r: (int(r["story"]), int(r["block"])))
        aa, bb, ab, ba = [column(block_rows, k).reshape(N, 4) for k in ("aa", "bb", "ab", "ba")]
        shared, independent = (aa + bb)/2, (ab + ba)/2
        j = shared - independent
        gaps[m] = j[:, 3]
        check(m + " A B C D (1e-3 nat)", j.mean(0)*1000, ref[m], 3)
        v = ci(j[:, 3] - j[:, 0])
        print(m, "D-A (nat)", v)
        if m == "yoco":
            check("D-A mean and CI", v, [.00426, .00368, .00485], 5)
            check("D shared, independent", [shared[:, 3].mean(), independent[:, 3].mean()],
                  [.01245, .00828], 5)
            check("D positive stories", (j[:, 3] > 0).sum(), 224, 0)
    print("YOCO minus Loop, D (nat)", ci(gaps["yoco"] - gaps["loop"]))

    overlap = read("overlap")
    pairs = sorted((int(r["story"]), int(r["block"])) for r in overlap)
    if pairs != [(s, i) for s in range(1, N+1) for i in range(1, 5)]:
        raise ValueError("Incomplete overlap data")
    for k, ref in [("within", [12.34, 28.36, 38.25, 63.33]),
                   ("other", [7.94, 8.83, 9.10, 10.53])]:
        values = [column([r for r in overlap if int(r["block"]) == i], k).mean() for i in range(1, 5)]
        check("Top 128 " + k, values, ref, 2)

    direction = sorted(read("direction"), key=lambda r: (int(r["story"]), int(r["draw"])))
    if [(int(r["story"]), int(r["draw"])) for r in direction] != [
            (s, i) for s in range(1, N+1) for i in range(4)]:
        raise ValueError("Incomplete direction draws")
    check("Channels per group", column(direction, "per_group").mean(), 525, 0)
    a, b = [column(direction, k).reshape(N, 4)*1000
            for k in ("aligned_minus_ind", "opposed_minus_ind")]
    for label, z, ref in [("aligned", a, [.193, .130, .256]),
                          ("opposed", b, [-.197, -.278, -.116]),
                          ("contrast", a-b, [.390, .291, .491])]:
        check(label + " mean and CI (1e-3 nat)", ci(z.mean(1)), ref, 3)
        print("  per draw", z.mean(0))


def prefixes():
    sums = np.zeros((4, N))
    counts = np.zeros((4, N), dtype=int)
    for r in read("prefix"):
        key = int(r["group"]), int(r["story"]) - 1
        if not (0 <= key[0] < 4 and 0 <= key[1] < N) or counts[key] or int(r["n"]) <= 0:
            raise ValueError("Invalid prefix data")
        sums[key], counts[key] = float(r["sum_delta"]), int(r["n"])
    np.testing.assert_array_equal(counts.sum(0), 32)
    draws = np.random.default_rng(68628).integers(N, size=(10000, N))
    for label, sel, n, ref in [
            ("prefix only", [1], 1582, [.15052, .12819, .17310]),
            ("other only", [2], 570, [-.05756, -.07218, -.04368]),
            ("both", [3], 2803, [.01311, .00723, .01901]),
            ("unseen", [0], 3237, [-.00800, -.01356, -.00234]),
            ("all", [0, 1, 2, 3], 8192, [.02638, .02098, .03173]),
            ("rest", [0, 2, 3], 6610, [-.00332, -.00714, .00058])]:
        number = counts[sel].sum(0)
        np.testing.assert_equal(number.sum(), n)
        check(f"{label}, n={n}, mean and CI", estimates(sums[sel].sum(0), number, draws), ref, 5)

    rows = read("strata")
    p, u, x, y = [column(rows, k) for k in ("n_prefix", "n_unseen", "sum_prefix", "sum_unseen")]
    np.testing.assert_equal(len(rows), 298)
    check("298 token strata", np.average(x/p - y/u, weights=np.minimum(p, u)), .06083, 5)


def remote():
    rows = read("remote")
    ids = {int(r["story"]) for r in rows}
    np.testing.assert_equal(len(ids), 245)
    n0 = None
    for kv, expected in [("DD", [1.210, .06366, 0]), ("AD", [-.004, .00495, .14523]),
                         ("DA", [1.210, .00137, .12866])]:
        data = sorted((r for r in rows if r["kv"] == kv), key=lambda r: int(r["story"]))
        np.testing.assert_array_equal([int(r["story"]) for r in data], sorted(ids))
        n = column(data, "n")
        if n0 is None:
            n0 = n
            np.testing.assert_equal(n.sum(), 893)
            np.testing.assert_equal(column(data, "n_positive").sum(), 791)
        np.testing.assert_array_equal(n, n0)
        check(kv + " attention difference (pp)", 100*column(data, "sum_mass_diff").sum()/n.sum(),
              expected[0], 3)
        check(kv + " loss contrast, baseline difference (nat)",
              [column(data, k).sum()/n.sum() for k in ("sum_delta_diff", "sum_base_diff")],
              expected[1:], 5)

    case = {r["condition"]: r for r in read("case")}
    ordered = [case[k] for k in ("repeat4", "h4", "h7", "h7_swap_v")]
    check("Example target probabilities (%)", 100*np.exp(column(ordered, "logp")),
          [2.28, 3.79, 8.71, .33], 2)
    check("Example attention (%)", 100*column(ordered[-2:], "mass"), [12.44, 12.44], 2)


def words():
    rng = np.random.default_rng(1219237)
    for word, size, n, ref in [("and", 162, 1444, [1.083, .924, 1.252]),
                               ("the", 129, 1196, [-.003, -.025, .018])]:
        data = sorted((r for r in read("words") if r["word"] == word), key=lambda r: int(r["story"]))
        np.testing.assert_array_equal(column(data, "story"), np.arange(1, size+1))
        draws = rng.integers(size, size=(10000, size))
        count = column(data, "n")
        np.testing.assert_equal(count.sum(), n)
        for distance in ("near", "far") if word == "and" else ("near",):
            a, b = [column(data, distance + k) for k in ("7", "8")]
            check(f"{distance} {word}, L7 L8 (pp)", [a.sum()/n, b.sum()/n],
                  {("near", "and"): [1.262, .179], ("far", "and"): [.001, -.011],
                   ("near", "the"): [-.034, -.030]}[distance, word], 3)
            result = estimates(a-b, count, draws)
            if distance == "near":
                check("  L7-L8 mean and CI (pp)", result, ref, 3)
            else:
                check("  L7-L8 mean (pp)", result[0], .012, 3)

    repeat = sorted(read("repeat"), key=lambda r: int(r["target_is_and"]))
    n = column(repeat, "n")
    z = column(repeat, "sum_delta")
    np.testing.assert_array_equal(n, [1552, 27])
    check("Near and, CE differences (other, same, all)", np.r_[z/n, z.sum()/n.sum()],
          [.0127, -.4996, .0039], 4)


if __name__ == "__main__":
    masks()
    prefixes()
    remote()
    words()
    print("Pilot summary checks passed.")
