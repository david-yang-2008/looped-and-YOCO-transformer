"""Verify the historical download and optionally reproduce the exact original weights ZIP."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(path, expected):
    with path.open("rb") as f:
        sha = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    if sha.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def archive(expected, dest):
    """Recreate the original ZIP_STORED archive, including timestamps, without a second upload."""
    if dest.exists():
        check(dest, expected)
        print("Existing archive verified:", dest)
        return
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        output = Path(tmp) / "weights.zip"
        with zipfile.ZipFile(output, "w", allowZip64=True) as z:
            for r in rows("verification/weight_zip.csv"):
                name = r["name"]
                src = ROOT / ("verification/weights_readme.txt" if name == "README.txt" else name)
                info = zipfile.ZipInfo(name, tuple(map(int, r["timestamp"].split("-"))))
                info.create_system = int(r["system"])
                info.external_attr = int(r["attr"])
                info.file_size = src.stat().st_size
                with z.open(info, "w") as w, src.open("rb") as f:
                    shutil.copyfileobj(f, w, 1 << 20)
        check(output, expected)
        if dest.exists():
            raise FileExistsError(dest)
        output.rename(dest)
    print("Recreated archive, SHA-256 verified:", dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, help="Write a byte-identical task3_weights.zip here")
    parser.add_argument("--require-weights", action="store_true", help="Fail on absent LFS objects")
    parser.add_argument("--load", action="store_true", help="Strict CPU load of all weights with PyTorch")
    args = parser.parse_args()
    published = dict(line.split("  ", 1)[::-1] for line in
                     (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines() if line)
    for name, sha in published.items():
        if name != "task3_weights.zip":
            check(ROOT / name, sha)
    report = json.loads((ROOT / "summary.json").read_bytes())
    check(ROOT / "sha256.csv", report["manifest_sha256"])
    for name, sha in report["code_sha256"].items():
        check(ROOT / name, sha)
    with zipfile.ZipFile(ROOT / "task3_results.zip") as z:
        for name in z.namelist():
            if (ROOT / name).read_bytes() != z.read(name):
                raise ValueError(f"Expanded results differ from original: {name}")
    present, missing = [], []
    manifest = rows("sha256.csv")
    for row in manifest:
        f = ROOT / row["path"]
        if f.name == "weights.pt":
            if not f.exists() or f.stat().st_size < 256:
                if f.exists() and "oid sha256:" + row["sha256"] not in f.read_text("ascii"):
                    raise ValueError(f"Invalid LFS pointer: {f}")
                missing.append(f)
                continue
            present.append(f)
        if f.stat().st_size != int(row["bytes"]):
            raise ValueError(f"Size mismatch: {f}")
        check(f, row["sha256"])
    if len(missing) + len(present) != 18:
        raise ValueError("Expected exactly 18 weight records")
    print(f"Code, metrics and archives OK. Weights verified: {len(present)}/18")
    if missing:
        print("Missing LFS objects:", ", ".join(p.parent.name for p in missing))
        if args.require_weights or args.zip or args.load:
            raise SystemExit("Fetch the missing weights with git lfs pull first.")
    if args.load:
        import sys
        import torch
        sys.path.insert(0, str(ROOT / "code"))
        from model import Model
        torch.set_num_threads(2)
        for path in present:
            obj = torch.load(path, map_location="cpu", weights_only=True)
            cfg = obj["config"]
            if obj["step"] != 5000 or path.parent.name != f"{cfg['arm']}_s{cfg['seed']}":
                raise ValueError(str(path))
            model = Model(cfg["arm"])
            model.load_state_dict(obj["model"], strict=True)
            del obj, model
        print("All checkpoints loaded strictly.")
    if args.zip:
        archive(published["task3_weights.zip"], args.zip.resolve())


if __name__ == "__main__":
    main()
