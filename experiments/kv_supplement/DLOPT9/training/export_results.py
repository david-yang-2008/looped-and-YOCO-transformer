"""Collect measurements, excluding checkpoints and raw corpus."""
import argparse,zipfile
from pathlib import Path
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('runs'))
    a=p.parse_args()
    root=a.out.resolve(strict=True)
    target=root/'measurements.zip'
    tmp=root/'measurements.zip.tmp'
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(root.rglob('*')):
            if path.is_file() and not path.is_symlink() and path.suffix in {'.csv','.svg','.md','.json','.jsonl','.log'}:
                z.write(path,path.relative_to(root))
    tmp.replace(target)
    print(target)
