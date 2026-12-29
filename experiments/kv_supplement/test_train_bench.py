"""Offline CPU-only integration tests. All synthetic inputs and outputs are temporary."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import benchmark_ext as bench
import pair_ext as pair
import run_controls as ctl
import train_ext as ext
from net import LM
import train


def tiny(variant, seed=19):
    torch.manual_seed(seed)
    return LM(variant, dim=32, heads=4, ffn=64, vocab=128)


def expect_error(fn, code=None):
    try:
        fn()
    except ctl.Pause as exc:
        assert exc.code == code
    except ValueError:
        assert code is None
    else:
        raise AssertionError("Failure expected")


def test_train(base, tr, val, p):
    guard = ctl.Guard(base / "STOP")

    def run(variant, out):
        return ext.execute(tiny(variant), 19, tr, val, {"test": True}, out, 1., guard, p)

    reference = base / "reference"
    cli = ["train.py", "--tiny", "--variant", "yoco", "--seed", "19", "--steps", str(p.steps),
           "--batch", str(p.batch), "--run", str(reference)]
    with patch.object(sys, "argv", cli), redirect_stdout(StringIO()):
        train.main()
    # Simulate request just after update #2 so stop and resume code paths both run.
    interrupted = base / "interrupted"
    target = ext.update

    def stop_after_two(*args, **kwargs):
        answer = target(*args, **kwargs)
        if args[3] == 2:
            guard.stop_file.touch()
        return answer

    with patch.object(ext, "update", side_effect=stop_after_two):
        expect_error(lambda: run("yoco", interrupted), 75)
    assert len(ctl.read_rows(interrupted / "metrics.csv")) == 2
    guard.stop_file.unlink()
    result = run("yoco", interrupted)
    assert result == run("yoco", interrupted)
    assert result["final_ce"] == ctl.read_json(reference / "done.json")["final_ce"]
    for key in ("train_ce", "grad_norm", "val_ce"):
        def values(folder):
            return [r[key] for r in ctl.read_rows(folder / "metrics.csv")]
        assert values(interrupted) == values(reference), key
    def weights(folder):
        return torch.load(folder / "last.pt", map_location="cpu", weights_only=True)["model"]
    a, b = weights(reference), weights(interrupted)
    assert all(torch.equal(a[k], b[k]) for k in a)
    expect_error(lambda: run("loop", interrupted))
    with patch.object(ctl, "STOP_AT", ctl.time.time() + 70):
        expect_error(lambda: run("yoco", base / "guard"), 76)
    assert not (base / "guard" / "last.pt").exists()
    aa, bb = [base / x for x in ext.WINDOWS]
    a = run("local_last", aa)
    b = run("local_first", bb)
    c = pair.compare(aa, bb, base / "pair", guard, fixture=True)
    assert c["final_ce_delta"] == a["final_ce"] - b["final_ce"]
    assert c["stories"] == p.stories and c["blocks"] == p.final_blocks
    expect_error(lambda: pair.compare(bb, aa, base / "wrong", guard, fixture=True))
    stories = ctl.read_rows(aa / "stories.csv")
    ids = sorted(x["story"] for x in stories)
    wrong = stories[1:] + stories[-1:]
    expect_error(lambda: pair.pair(stories, wrong, "story", ids))


def test_bench(tr, val, p):
    rows = []
    slots = list(bench.schedule())
    assert len(slots) == 49
    for name in bench.MODELS:
        assert sorted(pos for r, pos, m, b in slots if name == m) == list(range(1, 8))
        model = tiny(name, 9)
        ids = torch.from_numpy(val[:2*80].astype(np.int64)).reshape(2, 80)
        metric = bench.inference(model, ids, prefill=72, decode=8, check=True)
        assert metric["kv_mib"] == 2 * 2 * 80 * model.kv_groups * 32 * 4 / 2**20
        assert metric["cache_max_err"] < 1e-5
        speed = bench.training(model, tr, 1, p)
        assert speed["train_tok_s"] > 0 and metric["decode_tok_s"] > 0
        for r, pos, variant, batches in slots:
            if variant == name:
                for batch in batches:
                    rows.append(dict(metric, model=name, batch=batch, round=r, position=pos, **speed))
    assert len(bench.summarize_rows(rows)) == len(bench.MODELS) * len(bench.BATCHES)
    assert len(bench.paired(rows)) == len(bench.CONTRASTS) * 16
    expect_error(lambda: bench.summarize_rows(rows[1:]))


def main():
    torch.set_num_threads(2)
    p = ext.Plan(steps=4, seq=32, global_batch=4, batch=2, monitor_blocks=4,
                 final_blocks=8, stories=6)
    rng = np.random.default_rng(42)
    tr = rng.integers(3, 128, 128 * p.steps + 1, dtype=np.uint16)
    val = rng.integers(3, 128, 1608, dtype=np.uint16)
    val[200::201] = 2
    # Exercise both resume and the optional run deadline with synthetic inputs.
    with TemporaryDirectory() as d, patch.object(ctl, "STOP_AT", ctl.time.time() + 300):
        stream = StringIO()
        with redirect_stdout(stream):
            test_train(Path(d), tr, val, p)
            test_bench(tr, val, p)
        for line in stream.getvalue().splitlines():
            record = json.loads(line)
            assert 0 <= record["progress"] <= 100
    print("PASS CPU synthetic only: exact reference weights, resume, guard, P2 matching, cache and scheduling")


if __name__ == "__main__":
    main()
