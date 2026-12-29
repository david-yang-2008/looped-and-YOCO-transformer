"""Recompute the paired comparisons in q9.tex from published aggregates.

Run with Python 3.10+, numpy and pandas. No model weights or GPU required.
No inference is performed. Story intervals are conditional on the chosen weights.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path
import numpy as np
import pandas as pd

EX = Path(__file__).resolve().parents[1] / "experiments"
DATA = EX / "kv_reuse_5000"
SEEDS = [9, 19, 29]
MODELS = ["loop_norm", "yoco", "replay"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="optional directory for derived CSVs")
    out = parser.parse_args().out

    def show(name, table):
        print("\n", name, "\n", table.round(6).to_string())
        if out is not None:
            out.mkdir(exist_ok=True, parents=True)
            table.to_csv(out / (name + ".csv"), float_format="%.10g")

    runs = pd.read_csv(DATA / "runs.csv")
    checkpoints = pd.read_csv(DATA / "seed9/experiments.csv")
    tokenizer = EX / "kv_supplement/DLOPT9/training/tokenizer.json"
    sha = hashlib.sha256(tokenizer.read_bytes()).hexdigest()
    cols = ["train_sha256", "validation_sha256", "tokenizer_sha256"]
    hashes = checkpoints[cols].drop_duplicates()
    assert len(hashes) == 1 and hashes.tokenizer_sha256.iloc[0] == sha
    for trace in runs[runs.seed != 9].trace:
        meta = json.loads((DATA / trace).with_name("summary.json").read_text("utf-8-sig"))
        assert all(meta[k] == hashes[k].iloc[0] for k in cols)
    assert len(runs) == 22 and runs.steps.eq(5000).all() and runs.tokens.eq(163840000).all()
    assert np.allclose(np.exp(runs.final_ce), runs.final_ppl)
    ppl = runs.pivot(index="variant", columns="seed", values="final_ppl").loc[MODELS]
    show("ppl", ppl)
    print("Replay / loop_norm minus one (%)", (100 * (ppl.loc["replay"] /
                                                        ppl.loc["loop_norm"] - 1)).round(5).to_dict())
    lookup = runs.pivot(index="variant", columns="seed", values="final_ppl")
    differences = pd.DataFrame({"recompute": lookup.loc["loop_norm"] - lookup.loc["loop"],
                                "last": lookup.loc["yoco"] - lookup.loc["yoco_tied"]})
    show("round_norm_minus_tied", differences)
    bench = pd.read_csv(DATA / "benchmark/benchmarks.csv").set_index(["model", "batch"])
    perf = ["train_tok_s", "decode_tok_s", "kv_mib", "decode_peak_mib", "peak_mib"]
    show("replay_vs_recompute_percent", 100 * (
        bench.loc["replay", perf] / bench.loc["loop_norm", perf] - 1))
    train = pd.read_csv(DATA / "seed9/train.csv")
    grads = train.pivot(index="step", columns="variant", values="grad_norm")
    print("All ten above threshold after step 250", list(grads.loc[251:].index[
        grads.loc[251:].gt(1).all(axis=1)]))

    # Same 8 held-out stories at each checkpoint. Exclude the broader endpoint set.
    fixed = pd.read_csv(DATA / "seed9/fixed8.csv")
    assert fixed.n.eq(8).all()
    show("fixed8_A", fixed[fixed.layer == 5].pivot(
        index="variant", columns="step", values="h_cos").loc[MODELS])
    # Gradient of the mean loss. Never average the within-batch cosines.
    for n, file in [(8, "seed9/gradients.csv"), (64, "probes/representations/gradients.csv")]:
        g = pd.read_csv(DATA / file)
        if n == 8:
            show("grad_D", g.query("group=='o' and layer==4").pivot(
                index="variant", columns="step", values="cosine"))
            g = g[g.step == 5000]
        g = g[(g.group == "o") & (g.layer > 0)].copy()
        assert g.groupby("variant").size().eq(4).all()
        g["kappa_pct"] = (200 * g.cosine * g.norm_first * g.norm_second /
                          (g.norm_first ** 2 + g.norm_second ** 2))
        for col in ["cosine", "kappa_pct"]:
            show(f"grad{n}_{col}", g.pivot(index="variant", columns="layer", values=col))
    layers = pd.read_csv(DATA / "seed9/layers.csv")
    layers = layers[(layers.layer >= 5) & (layers.step == 5000)]
    assert layers.groupby(["variant", "layer"]).story.nunique().eq(256).all()
    show("paired_layers", layers[layers.variant.isin(MODELS)].groupby(
        ["variant", "layer"])[["h_cos", "q_cos", "k_cos", "v_cos"]].mean())
    ranks = pd.read_csv(DATA / "probes/representations/ranks.csv")
    show("rank", ranks[ranks.matrix.isin(["H4", "H8"])].pivot(
        index="variant", columns="matrix", values="effective_rank"))

    # One story is a single paired observation across all masks and models.
    raw = pd.read_csv(DATA / "seed9/interventions.csv").set_index(
        ["variant", "story"]).sort_index()
    assert raw.index.is_unique
    a, b, c = (raw.loc[m] for m in MODELS)
    assert len(a) == 256 and a.index.equals(b.index) and b.index.equals(c.index)
    assert raw.step.eq(5000).all()
    rng = random.Random(966)
    ix = np.array([rng.choices(range(len(a)), k=len(a)) for _ in range(5000)])
    paired = []

    def describe(pair, name, delta):
        assert delta.index.equals(a.index) and np.isfinite(delta).all()
        x = delta.to_numpy()
        lo, hi = np.quantile(x[ix].mean(1), [0.025, 0.975])
        paired.append((pair, name, x.mean(), lo, hi, int((x < 0).sum()), int((x > 0).sum())))

    # 5,000 paired draws, as in the original tables and attention analysis.
    for row, model in zip((a, b, c), MODELS):
        describe(model, "late-early", row.last4 - row.first4)
        describe(model, "L8-L7", row.L8 - row.L7)
    for ref, test, label in [(a, b, "yoco-loop_norm"), (a, c, "replay-loop_norm"),
                             (c, b, "yoco-replay")]:
        d = test - ref
        describe(label, "late-early", d.last4 - d.first4)
        describe(label, "L4-L3", d.L4 - d.L3)
        describe(label, "L8-L7", d.L8 - d.L7)
        describe(label, "stage_gap", d.L8 - d.L7 - d.L4 + d.L3)
    for col in ["L7", "L8", "last4"]:
        describe("replay-yoco", col, c[col] - b[col])
    show("paired_5000", pd.DataFrame(paired, columns=[
        "comparison", "intervention", "mean", "lo", "hi", "n_negative", "n_positive"
    ]).set_index(["comparison", "intervention"]))
    paired = []
    archive_draws = ix
    ix = np.random.default_rng(966).integers(0, len(a), (10000, len(a)))
    # ce128 is unmasked CE over the last 32 targets. Mask columns are increments.
    for ref, label in [(a, "loop_norm"), (b, "yoco")]:
        d = c - ref
        pair = "replay-" + label
        describe(pair, "intact", d.ce128)
        for col in ["first4", "last4", "L7", "L8"]:
            describe(pair, "masked_" + col, d.ce128 + d[col])
            describe(pair, "change_" + col, d[col])
            np.testing.assert_allclose(d.ce128 + d[col],
                                       (c.ce128 + c[col]) - (ref.ce128 + ref[col]))
    geo = pd.read_csv(DATA / "probes/attention/geometry.csv").set_index(
        ["layer", "story"]).sort_index()
    assert geo.index.is_unique
    assert geo.loc[5].index.equals(a.index) and geo.loc[8].index.equals(a.index)
    show("geometric_means", np.exp(np.log(geo).groupby(level=0).mean()))
    print("L8 > L5 in geometry", (geo.loc[8] > geo.loc[5]).sum().to_dict())
    att = pd.read_csv(DATA / "probes/attention/attention.csv")
    show("attention", att.query("variant=='yoco' and layer in [5,8]").set_index(
        "layer")[["far", "first1", "first8", "mask_first1", "mask_first8", "delta_ce"]])
    # Paired window comparison. Do not infer missing seed-9 block scores.
    for seed in [9, 19]:
        if seed == 9:
            delta = raw.loc["local_last"].ce128 - raw.loc["local_first"].ce128
        else:
            delta = pd.read_csv(DATA / "windows/paired_stories.csv").set_index("story").delta_ce.sort_index()
        describe(f"window_s{seed}", "last-first", delta)
        if seed == 19:
            # Use both resampling conventions for comparison with the archive.
            orig = archive_draws
            print("Seed 19 window, archived 5000-draw CI",
                  np.quantile(delta.to_numpy()[orig].mean(1), [.025, .975]))
    for seed in SEEDS:
        f = pd.read_csv(EX / f"ffn_gate/stories_s{seed}.csv")
        assert f.seed.eq(seed).all()
        val = f.pivot(index="story", columns=["call", "condition"], values="delta_ce").sort_index()
        gap = val[8] - val[5]
        assert gap.index.equals(a.index)
        if seed == 9:
            np.testing.assert_allclose(gap["mask"], b.L8 - b.L5, atol=1e-5)
        for col in ["mask", "restore_gate", "restore_up", "restore_ffn"]:
            describe(f"gate_s{seed}", col, gap[col])
            if col != "mask":
                describe(f"gate_s{seed}", "shrink_" + col, gap["mask"] - gap[col])
        states = pd.read_csv(EX / f"ffn_gate/cosines_s{seed}.csv")
        assert states.seed.eq(seed).all() and states.groupby("call").story.nunique().eq(256).all()
        means = states.groupby("call")[["input", "after_attn", "after_ffn", "ffn_update"]].mean()
        show(f"states_s{seed}", means)
    show("paired", pd.DataFrame(paired, columns=[
        "comparison", "intervention", "mean", "lo", "hi", "n_negative", "n_positive"
    ]).set_index(["comparison", "intervention"]))
    blocks = pd.read_csv(DATA / "windows/paired_blocks.csv")
    assert sorted(blocks.block) == list(range(64, 256))
    np.testing.assert_allclose(blocks.delta_ce, blocks.local_last_ce - blocks.local_first_ce)
    print("Seed 19 window blocks: mean and negative count",
          blocks.delta_ce.mean(), (blocks.delta_ce < 0).sum())


if __name__ == "__main__":
    main()
