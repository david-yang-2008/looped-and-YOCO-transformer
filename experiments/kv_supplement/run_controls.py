"""Shared experiment controls. No network I/O, no implicit fallback to a different corpus."""
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "DLOPT9" / "training"))
# Optional ISO 8601 deadline for this machine, including any desired shutdown buffer.
_deadline = os.environ.get("KV_STOP_AT")
STOP_AT = dt.datetime.fromisoformat(_deadline).timestamp() if _deadline else math.inf
SEED9 = ROOT / "DLOPT9" / "data"
HASHES = ("train_sha256", "validation_sha256", "tokenizer_sha256")


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as fd:
        return list(csv.DictReader(fd))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path, rows, fields=None):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def baseline(name):
    row, = [row for row in read_rows(SEED9 / "experiments.csv")
            if row["variant"] == name and row["seed"] == "9" and row["steps"] == "5000"]
    return row


def verify_stream(info, variant):
    row = baseline(variant)
    if any(info[key] != row[key] for key in HASHES):
        raise ValueError("Data or tokenizer not identical to the archived seed=9 run")


def progress(pct, step_text, speed_text="", eta_min=None, **extra):
    print(json.dumps(dict(progress=round(pct, 3), step_text=step_text,
                          speed_text=speed_text, eta_min=eta_min, **extra),
                     ensure_ascii=False, allow_nan=False), flush=True)


class Pause(Exception):
    def __init__(self, code, reason):
        self.code = code
        self.reason = reason
        super().__init__(reason)


class Guard:
    def __init__(self, stop_file=None):
        self.stop_file = stop_file or ROOT / "STOP"
        self.signaled = False
        signal.signal(signal.SIGINT, self.request)
        signal.signal(signal.SIGTERM, self.request)

    def request(self, *args):
        self.signaled = True

    def check(self, required_s=60):
        if self.signaled or self.stop_file.exists():
            raise Pause(75, "收到中止请求")
        if not math.isfinite(required_s) or required_s < 0:
            raise ValueError("Invalid time estimate")
        if time.time() + required_s >= STOP_AT:
            raise Pause(76, "预计无法在 KV_STOP_AT 指定的截止时间前结束")
