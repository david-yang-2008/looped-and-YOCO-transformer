"""Local packaging only. Cut the exact training prefix after checking the full corpus."""
from pathlib import Path
import hashlib, json, sys
HERE = Path(__file__).resolve().parent
ORIGINAL = {
    "train": "c1d0f279cd9afd71cb6cb8820d5c246731ea2090cc64099ad1cd87d359d3a630",
    "validation": "c43b5c3080e7ba19677661d0d94cfee205f859be1af9397768293dedd8174395",
    "tokenizer": "bcd04f0eadf90287bd26e1a183ac487d8a141b09b06aecb7725bbdd343640f2e",
}
N = {"train": 5000*64*512+1, "validation":5070729}

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):
            h.update(block)
    return h.hexdigest()

def prepare(src, dst):
    meta=json.loads((src/'meta.json').read_text(encoding='utf-8-sig'))
    if src.resolve()==dst.resolve() or (meta['dtype'],meta['eos_id'],meta['vocab_size'])!=('<u2',2,32000):
        raise ValueError('Need a separate output and the task-2 token format')
    for k,expected in ORIGINAL.items():
        if meta[k+'_sha256']!=expected or (k in N and sha(src/(k+'.bin'))!=expected):
            raise ValueError('Wrong original '+k)
    dst.mkdir()
    output=dict(original=ORIGINAL,dtype='<u2',tokens=N,sha256={})
    for k,n in N.items():
        dest=dst/(k+'.bin')
        with (src/dest.name).open('rb') as f, dest.open('xb') as g:
            left=2*n
            while left:
                b=f.read(min(left,4<<20))
                if not b:
                    raise IOError('Incomplete source')
                g.write(b)
                left-=len(b)
        output['sha256'][k]=sha(dest)
    (dst/'meta.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(output)

if __name__=='__main__':
    prepare(Path(sys.argv[1]),HERE/'data')
