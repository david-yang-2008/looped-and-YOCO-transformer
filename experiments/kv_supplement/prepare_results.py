"""Restore the original analysis layout from the sibling public data release.

Uses the standard library only. Check every input before creating any copies.
Rerunning leaves identical files alone and refuses to overwrite other results.
"""
import argparse
import hashlib
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
PUBLIC = ROOT.parent / "kv_reuse_5000"
ART = ROOT / "artifacts"
FOLDERS = {
    "seed9": ROOT / "DLOPT9" / "data",
    "probes/stability": ART / "P0-1",
    "probes/attention": ART / "P0-2",
    "probes/representations": ART / "P0-3",
    "benchmark": ART / "P0-4",
    "windows": ART / "P2-pair",
    "summary": ART / "report",
}


def plan(seed9_only=False):
    for line in (PUBLIC / "SHA256SUMS").read_text(encoding="utf-8-sig").splitlines():
        digest, name = line.split("  ", 1)
        source = PUBLIC / name
        if source.resolve().relative_to(PUBLIC).as_posix() != name:
            raise ValueError(f"Invalid input path: {name}")
        if source.suffix not in {".csv", ".json"}:
            continue
        parent = source.parent.relative_to(PUBLIC)
        if seed9_only and parent != Path("seed9"):
            continue
        if parent.as_posix() in FOLDERS:
            folder = FOLDERS[parent.as_posix()]
        elif parent.parent == Path("runs"):
            prefix = "P2-" if parent.name.startswith("local_") else "P1-"
            folder = ART / (prefix + parent.name)
        else:
            continue  # The generated overview runs.csv has no raw counterpart.
        target = folder / source.name
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch: {name}")
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise FileExistsError(f"Different results already exist at {target}")
        else:
            yield source, target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed9-only", action="store_true",
                        help="Prepare baseline references only, for fresh runs.")
    copies = list(plan(parser.parse_args().seed9_only))
    for source, target in copies:
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    print(f"Prepared {len(copies)} files from {PUBLIC.name}.")
