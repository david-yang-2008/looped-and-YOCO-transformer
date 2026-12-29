"""Fast CPU-only integration check, with an interrupted run and exact CPU resume."""
import contextlib, csv, io, json, os, sys, tempfile, zipfile
from pathlib import Path
import torch
import train, summarize, export_results
from net import VARIANTS
from unittest.mock import patch
import subprocess


def tiny(folder, variant):
    run=folder/(variant+"_s9")
    cli=["train.py","--tiny","--variant",variant,"--run",str(run),"--steps","2"]
    with patch.object(sys, "argv", cli), contextlib.redirect_stdout(io.StringIO()):
        train.main()
    return run


def main():
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d)/"runs"
        folder.mkdir()
        (folder/"PAUSE").touch()
        first=tiny(folder,"yoco")
        assert json.loads((first/"paused.json").read_text())["step"]==1
        (folder/"PAUSE").unlink()
        for v in VARIANTS:
            run=tiny(folder,v)
            assert (run/"done.json").is_file()
            with (run/"metrics.csv").open() as f:
                assert [r["step"] for r in csv.DictReader(f)]==["1","2"]
            print(v,"OK",flush=True)
        other=tiny(Path(d)/"control","yoco")
        state=lambda r: torch.load(r/"last.pt",map_location="cpu",weights_only=True)["model"]
        a,b=state(first),state(other)
        assert all(torch.equal(a[k],b[k]) for k in a)
        summarize.main(["--out",str(folder),"--bootstrap","50"])
        with (folder/"results"/"effects_by_seed.csv").open(encoding="utf-8-sig") as f:
            assert len(list(csv.DictReader(f)))==17
        subprocess.run([sys.executable,export_results.__file__,"--out",str(folder)],check=True)
        with zipfile.ZipFile(folder/"measurements.zip") as z:
            assert z.testzip() is None and not any(p.endswith(".pt") for p in z.namelist())
            assert "results/training_curves.svg" in z.namelist()
        print("PASS: synthetic CPU training, exact resume, summary, ZIP")


if __name__=="__main__":
    main()
