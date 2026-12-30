"""Offline audit of the Task 3 full plan. Run with py -3 -B audit_download.py.

--partial checks completed runs while sync is active, ignoring mutable queue
reports and files still in transfer. --weights additionally needs local PyTorch.
Only the audit directory is written. No code is imported from the mirror or ZIP.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "code"
SEEDS = (9, 19, 29)
ARMS = ("R", "W", "WS", "D", "C", "S")
PLAN = {f"{arm}_s{seed}": (arm, seed) for seed in SEEDS for arm in ARMS}
FILES = ("metrics.csv", "blocks.csv", "gradients.csv", "weights.pt")
REPORTS = ("runs.csv", "pairs.csv", "summary.csv", "report.md")
STORIES = "1eb4f218f35e867ec5411a2771fb529f29579052e14fb70403a3eef4ce94ff74"
STEPS, SEQ, BATCH, MONITOR, FINAL = 5000, 512, 64, 64, 192


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    require(isinstance(data, dict), f"{path.name} must be a JSON object")
    return data


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f, strict=True)


def check_fields(obj, expected):
    for key, value in expected.items():
        require(obj.get(key) == value and type(obj[key]) is type(value), f"incorrect {key}")


def number(obj, key, lower=0):
    n = float(obj[key])
    require(math.isfinite(n) and n >= lower, f"invalid {key}")
    return n


def check_ppl(ce, ppl):
    require(ppl > 0 and math.isclose(math.log(ppl), ce, abs_tol=1e-7), "CE/PPL mismatch")


def protocol():
    code = b"".join((SOURCE / name).read_bytes() for name in ("train.py", "model.py", "replay.py"))
    data = read(SOURCE / "data/meta.json")["sha256"]
    return dict(protocol="task3-" + hashlib.sha256(code).hexdigest()[:16],
                steps=STEPS, seq=SEQ, batch=4, accum=16, global_batch=BATCH,
                monitor=MONITOR, final=FINAL, precision="bf16",
                train_sha256=data["train"], validation_sha256=data["validation"],
                lr=0.0003, weight_decay=0.01, clip=1.0)


def check_stats(folder, done):
    speeds, peaks, clips = [], [], 0
    for i, row in enumerate(rows(folder / "metrics.csv"), 1):
        require(int(row["step"]) == i and int(row["tokens"]) == i * SEQ * BATCH,
                f"incorrect step or token count at row {i}")
        number(row, "train_ce")
        clips += number(row, "grad_norm") > 1
        speeds.append(number(row, "tokens_per_s"))
        peaks.append(number(row, "peak_allocated_mib"))
        if i in (1, 50, 250, STEPS) or i % 100 == 0:
            check_ppl(number(row, "val_ce"), number(row, "val_ppl"))
        else:
            require(row["val_ce"] == row["val_ppl"] == "", f"unexpected monitor at step {i}")
    require(len(speeds) == STEPS and min(speeds) > 0, "expected 5000 steps with positive speed")
    for key, expected in (("median_tok_s", statistics.median(speeds)),
                          ("peak_mib", max(peaks)), ("clip_rate", clips / STEPS)):
        require(math.isclose(number(done, key), expected, rel_tol=1e-12), f"incorrect {key}")

    losses = []
    for i, row in enumerate(rows(folder / "blocks.csv"), MONITOR):
        require((int(row["block"]), int(row["first_target"]), int(row["last_target"]))
                == (i, i * SEQ + 1, (i + 1) * SEQ), f"incorrect target range in block {i}")
        losses.append(number(row, "ce"))
    require(len(losses) == FINAL, "expected 192 final blocks")
    ce = number(done, "final_ce")
    require(abs(statistics.mean(losses) - ce) <= 5e-6, "final CE differs from block mean")
    check_ppl(ce, number(done, "final_ppl"))
    require(number(done, "seconds") > 0 and number(done, "cache_error") <= 0.02,
            "invalid run time or cache error")

    layers = list(rows(folder / "gradients.csv"))
    require([r["layer"] for r in layers] == list("ABCD"), "incorrect gradient layers")
    for row in layers:
        require(row["stories_sha256"] == STORIES, "incorrect diagnostic stories")
        first, second = number(row, "first"), number(row, "second")
        number(row, "diff")
        require(second > 0 and math.isclose(number(row, "ratio"), first / second, rel_tol=1e-6)
                and number(row, "cosine", -1.00001) <= 1.00001, "invalid gradient statistics")


def check_weights(path, config):
    import torch
    from model import Model

    saved = torch.load(path, map_location="cpu", weights_only=True)
    check_fields(saved, dict(step=STEPS, config=config))
    model = Model(config["arm"])
    model.load_state_dict(saved["model"], strict=True)
    for name, param in model.named_parameters():
        require(saved["model"][name].dtype == param.dtype and torch.isfinite(param).all().item(),
                f"incorrect dtype or non-finite parameter {name}")


def check_run(folder, expected, digests, weights, partial):
    cfg = read(folder / "config.json")
    check_fields(cfg, expected)
    for key in ("gpu", "torch"):
        require(isinstance(cfg[key], str) and cfg[key].strip(), f"missing {key}")
    arm = cfg["arm"]
    params = 33694208 if arm in ("WS", "S", "D") else 33169920
    kv = 4.0 if arm in ("R", "S") else 2.25
    done = read(folder / "done.json")
    check_fields(done, cfg)
    check_fields(done, dict(success=True, tokens=STEPS * SEQ * BATCH, final_targets=FINAL * SEQ,
                            params=params, non_embed=params - 32000 * 512, kv_mib_bf16=kv,
                            cache_bytes=int(kv * 2**20), cache_element_size=2))
    require(set(done["files"]) == set(FILES) and
            all(re.fullmatch("[a-f0-9]{64}", digest) for digest in done["files"].values()),
            "incorrect done.json file list or SHA256 digest")
    for name in ("config.json", "done.json", *FILES):
        path = folder / name
        if partial and name == "weights.pt" and not path.is_file():
            require(not (folder / "verified.json").exists(), "receipt without weights")
            continue
        digest = digests[path] = sha(path)
        if name in FILES:
            require(done["files"][name] == digest, f"{name} SHA256 mismatch")
    check_stats(folder, done)
    receipt = folder / "verified.json"
    if partial and not receipt.exists():
        return done, False
    check_fields(read(receipt), dict(sha256=done["files"]["weights.pt"]))
    digests[receipt] = sha(receipt)
    if weights:
        check_weights(folder / "weights.pt", cfg)
    return done, True


def check_reports(runs):
    # The local report generator writes to a throwaway tree. Allow for the
    # Windows newline convention in Markdown and CSV on a Linux-origin mirror.
    import report
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for name in PLAN:
            (root / name).mkdir()
            (root / name / "done.json").write_bytes((runs / name / "done.json").read_bytes())
        report.build(root)
        for name in ("runs.csv", "pairs.csv", "report.md"):
            require((runs / name).read_text(encoding="utf-8") == (root / name).read_text(encoding="utf-8"),
                    f"{name} differs from recomputed report")
        # Python versions can round the final bit of statistics.stdev differently.
        expected = list(rows(root / "summary.csv"))
        actual = list(rows(runs / "summary.csv"))
        require(len(expected) == len(actual), "wrong number of summary rows")
        for row, other in zip(expected, actual):
            require(row.keys() == other.keys(), "wrong columns in summary.csv")
            for key, value in row.items():
                if other[key] != value:
                    require(key.startswith(("sd_", "mean_")) and value and other[key] and
                            math.isclose(float(value), float(other[key]), rel_tol=1e-12),
                            f"summary.csv differs for {row['contrast']} {key}")
            if row["contrast"] != "F-WS":
                require(int(row["n"]) == len(SEEDS), f"incomplete pairing for {row['contrast']}")


def check_archive(mirror, digests):
    archive = mirror / "results.zip"
    expected = {p.relative_to(mirror).as_posix(): digest for p, digest in digests.items()
                if p.name not in ("verified.json", "weights.pt")}
    code = {f"code/{name}": SOURCE / name for name in
            ("train.py", "model.py", "replay.py", "run.py", "report.py", "prepare.py", "data/meta.json")}
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        require(len(names) == len(z.infolist()), "duplicate ZIP entries")
        for path in (SOURCE / "test_model.py", SOURCE / "test_pipeline.py", SOURCE / "remote_snapshot.py"):
            name = "code/" + path.name
            if name in names:
                code[name] = path
        expected.update({name: sha(path) for name, path in code.items()})
        require(names == set(expected), f"unexpected or missing ZIP entries {sorted(names ^ set(expected))}")
        for name, digest in expected.items():
            require(hashlib.sha256(z.read(name)).hexdigest() == digest, f"ZIP differs for {name}")
    digests[archive] = sha(archive)
    return {name: expected[name] for name in code}


def audit(mirror, partial, weights):
    runs = mirror / "runs"
    require(runs.is_dir(), f"missing {runs}")
    extra = sorted(p.name for p in runs.glob("*_s*") if p.is_dir() and p.name not in PLAN)
    require(not extra, f"unexpected runs {extra}")
    base = protocol()
    status = runs / "status.json"
    phase = read(status).get("phase") if status.is_file() else None
    digests, completed, waiting, missing = {}, {}, [], []
    environment = None
    for name, (arm, seed) in PLAN.items():
        folder = runs / name
        if not (folder / "done.json").is_file():
            require(not (folder / "verified.json").exists(), f"{name} receipt without done.json")
            missing.append(name)
            continue
        try:
            done, verified = check_run(folder, dict(base, arm=arm, seed=seed), digests, weights, partial)
            env = (done["gpu"], done["torch"])
            if environment is None:
                environment = env
            require(environment == env, "GPU/PyTorch mismatch across paired runs")
        except Exception as exc:
            raise ValueError(f"{name}: {exc}") from exc
        if not verified:
            waiting.append(name)
        completed[name] = dict(final_ce=done["final_ce"], final_ppl=done["final_ppl"],
                               verified=verified)
    code = {}
    if not partial:
        require(not missing, f"missing completed runs {missing}")
        check_fields(read(status), dict(phase="plan_complete", plan="full"))
        check_fields(read(runs / "session.json"), dict(plan="full"))
        check_reports(runs)
        for name in (*REPORTS, "status.json", "session.json"):
            digests[runs / name] = sha(runs / name)
        code = check_archive(mirror, digests)
    summary = dict(status="partial" if partial else "passed", phase=phase,
                   audited_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   expected=len(PLAN), completed=len(completed), verified=len(completed) - len(waiting),
                   loaded_weights=len(completed) - len(waiting) if weights else 0,
                   paired_seeds=[s for s in SEEDS if all(completed.get(f"{a}_s{s}", {}).get("verified")
                                                          for a in ARMS)],
                   pending_runs=missing, pending_downloads=waiting, protocol=base["protocol"],
                   archive_checked=bool(code), code_sha256=code, runs=completed)
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(("path", "bytes", "sha256"))
    for path, digest in sorted(digests.items()):
        writer.writerow((path.relative_to(mirror).as_posix(), path.stat().st_size, digest))
    return summary, buf.getvalue().encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", type=Path, default=HERE.parent)
    parser.add_argument("--out", type=Path, default=HERE / "audit")
    parser.add_argument("--partial", action="store_true", help="check only completed runs during sync")
    parser.add_argument("--weights", action="store_true", help="strictly load each verified model on CPU")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(SOURCE))
    try:
        if args.weights:
            import torch
            torch.set_num_threads(2)
        summary, manifest = audit(args.mirror, args.partial, args.weights)
        prefix = "partial_" if args.partial else ""
        args.out.mkdir(parents=True, exist_ok=True)
        summary["manifest_sha256"] = hashlib.sha256(manifest).hexdigest()
        result = json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2)
        with tempfile.TemporaryDirectory(dir=args.out) as temp:
            for name, content in (("sha256.csv", manifest), ("summary.json", (result + "\n").encode())):
                path = Path(temp) / (prefix + name)
                path.write_bytes(content)
                path.replace(args.out / path.name)
        print(result)
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
