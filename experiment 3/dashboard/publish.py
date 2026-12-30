"""Publish a local snapshot of the Task 3 mirror. No network or training dependencies."""
import csv
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time


HERE = Path(__file__).resolve().parent
ARMS = ("R", "W", "WS", "D", "C", "S")
SEEDS = (9, 19, 29)


def _number(value):
    """Missing, partial and non-finite measurements must not become zeros."""
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _object(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict):
            json.dumps(data, allow_nan=False)  # Reject JSON extensions such as NaN.
            return data
    except (OSError, ValueError, RecursionError):
        pass
    return {}


def _step(row):
    step = _number(row.get("step"))
    return int(step) if step and step.is_integer() and step > 0 else 0


def _point(row, step):
    return [step, _number(row.get("train_ce")), _number(row.get("val_ppl")),
            _number(row.get("grad_norm")), _number(row.get("tokens_per_s", row.get("tok_s"))),
            _number(row.get("peak_allocated_mib"))]


def _history(path, live):
    # train.py saves a full CSV less often than run.py emits progress.
    kept = {}
    last = None
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                step = _step(row)
                if not step or None in row.values():
                    continue
                point = _point(row, step)
                if point[1] is None:
                    continue
                if step % 10 == 0 or point[2] is not None:
                    kept[step] = point
                if last is None or step >= last[0]:
                    last = point
    except (OSError, UnicodeError, csv.Error):
        pass
    if last is not None:
        kept[last[0]] = last
    csv_step = last[0] if last else 0
    live_step = _step(live)
    if live_step > csv_step:
        point = _point(live, live_step)
        if point[1] is not None:
            kept[live_step] = point
    # At equal steps the CSV retains unrounded speed, validation and GPU memory.
    return max(csv_step, live_step), [kept[s] for s in sorted(kept)]


def _weights(folder, done):
    # The synchronizer hashes the downloaded file and writes the receipt.
    files = done.get("files")
    expected = files.get("weights.pt") if isinstance(files, dict) else None
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
        return False
    digest = _object(folder / "verified.json").get("sha256")
    return (isinstance(digest, str) and digest.lower() == expected.lower()
            and (folder / "weights.pt").is_file()
            and (folder / "weights.pt").stat().st_size > 256)


def _run(root, status, arm, seed):
    name = f"{arm}_s{seed}"
    folder = root / name
    done = _object(folder / "done.json")
    if (done.get("success") is not True or done.get("arm") != arm
            or done.get("seed") != seed):
        done = {}
    live = status if status.get("run") == name else {}
    step, history = _history(folder / "metrics.csv", live)
    return dict(arm=arm, seed=seed, step=step, done=done or None,
                weights=_weights(folder, done), history=history)


def publish():
    """Replace data.js atomically next to this script and return its snapshot."""
    root = HERE.parent / "runs"
    state = _object(HERE.parent / "verification/lease.json")
    status = _object(root / "status.json")
    snapshot = dict(
        updated=_number(state.get("updated")) or 0,
        connected=state.get("connected") is True,
        note=state.get("note") if isinstance(state.get("note"), str) else "",
        device=state.get("device") if isinstance(state.get("device"), str) else "",
        status=status,
        lease=state.get("lease") if isinstance(state.get("lease"), dict) else {},
        runs=[_run(root, status, arm, seed) for seed in SEEDS for arm in ARMS],
    )
    payload = json.dumps(snapshot, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=HERE,
                                     prefix=".data-", suffix=".tmp", delete=False) as stream:
        tmp = Path(stream.name)
    try:
        tmp.write_text("window.TASK3=" + payload + ";\n", encoding="utf-8")
        for attempt in range(5):
            try:
                os.replace(tmp, HERE / "data.js")
                break
            except PermissionError:  # A Windows reader may hold the destination briefly.
                if attempt == 4:
                    raise
                time.sleep(0.05)
    finally:
        tmp.unlink(missing_ok=True)
    return snapshot


if __name__ == "__main__":
    publish()
