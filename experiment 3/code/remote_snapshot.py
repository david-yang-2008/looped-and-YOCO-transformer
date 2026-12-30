"""Read-only Task 3 export. Invoked by sync.py over an authenticated SSH channel."""
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import zipfile


HERE = Path(__file__).resolve().parent
RUNS = tuple(f"runs/{arm}_s{seed}" for seed in (9, 19, 29)
             for arm in ("R", "W", "WS", "D", "C", "S", "F"))
DETAIL = ("config.json", "metrics.csv", "blocks.csv", "gradients.csv", "done.json")
SMALL = ("runs/status.json", "runs/session.json", "runs/runs.csv", "runs/pairs.csv",
         "runs/summary.csv", "runs/report.md") + tuple(
             f"{run}/{name}" for run in RUNS for name in DETAIL)
LARGE = ("results.zip",) + tuple(f"{run}/weights.pt" for run in RUNS)
TERMINAL = ("plan_complete", "paused", "paused_before_group", "error")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file(name):
    path = HERE / name
    if path.resolve() != path:
        raise ValueError("No symbolic links")
    return path


def _busy():
    # run.py holds the exclusive lock until report generation and packing finish.
    lock = _file("runs/queue.lock")
    if not lock.is_file():
        return False
    import fcntl
    with lock.open("rb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def snapshot(known):
    busy = _busy()
    hashes = {}
    phase = None
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as out:
        for name in SMALL:
            path = _file(name)
            if not path.is_file():
                continue
            data = path.read_bytes()
            if name == "runs/status.json":
                phase = json.loads(data).get("phase")
            hashes[name] = hashlib.sha256(data).hexdigest()
            if hashes[name] != known.get(name):
                out.writestr(name, data)
        archive = _file("results.zip")
        if not busy and phase in TERMINAL and archive.is_file():
            hashes["results.zip"] = sha256(archive)
        out.writestr("manifest.json", json.dumps(dict(hashes=hashes, busy=busy)))
    return buf.getvalue()


def main(args):
    if len(args) == 2 and args[0] == "snapshot":
        sys.stdout.buffer.write(snapshot(json.loads(args[1])))
    elif len(args) == 3 and args[0] == "fetch" and args[1] in LARGE:
        with _file(args[1]).open("rb") as stream:
            stream.seek(int(args[2]))
            shutil.copyfileobj(stream, sys.stdout.buffer, length=256 * 1024)
    else:
        raise ValueError("Unsupported export")


if __name__ == "__main__":
    main(sys.argv[1:])
