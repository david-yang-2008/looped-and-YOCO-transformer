"""Replay CPU tests in a NEW folder. The model package must be trusted. No network requests."""
from pathlib import Path
import argparse, hashlib, json, subprocess, sys, shutil
from summarize_cpu import load, MODES, SEEDS, join_decode, summarize

CODE=Path(__file__).resolve().parent
HERE=CODE.parent/'experiments'/'cpu_eval'
def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def run(script,*args):
    subprocess.run([sys.executable,"-B",str(CODE/script),*map(str,args)],check=True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package',type=Path,required=True,help='Folder containing all 3 *_best.pt files and model code')
    p.add_argument('--validation',type=Path,required=True)
    p.add_argument('--stories',type=Path,required=True)
    p.add_argument('--out',type=Path)
    p.add_argument('--check-only',action='store_true')
    a=p.parse_args()
    pkg=a.package.resolve()
    tok=pkg/'tokenizer.json'
    meta=load(HERE/'cpu/checkpoints.json')
    runs=load(HERE/'cpu/decode_runs.json')
    cfg=meta['standard']['config']
    expected={tok:cfg['tokenizer_sha256'],a.validation:cfg['validation_sha256'],
              a.stories:load(HERE/'layers/standard/gradient/gradient_summary.json')['data_sha256']}
    expected.update({pkg/k:h for k,h in runs[0]['source'].items()})
    expected.update({pkg/(m+'_best.pt'):meta[m]['sha256'] for m in MODES})
    for f,h in expected.items():
        if digest(f)!=h: raise ValueError('SHA256 mismatch: '+str(f))
    print('All input SHA256 checks passed.',flush=True)
    if a.check_only: return
    if not a.out: p.error('Pass --out with a new directory, or use --check-only')
    dest=a.out.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    root=dest/'cpu_eval'
    root.mkdir()
    for mode in MODES:
        shutil.copy2(HERE.parent/(mode+'.csv'),dest/(mode+'.csv'))
    for phase in ('check','time'):
        run('kv_cache_analysis.py','--package',pkg,'--validation',a.validation,'--out',root/'cpu','--mode',phase)
    for m in MODES:
        out=root/'layers'/m
        run('hidden_states.py','--model-dir',pkg,'--tokenizer',tok,'--checkpoint',pkg/(m+'_best.pt'),
            '--stories',a.stories,'--out',out/'probe')
        run('gradient_analysis.py','--package',pkg,'--mode',m,'--data',a.stories,
            '--out',out/'gradient','--interventions',out/'probe/interventions.csv')
    # q9_eval.py expects a repository with a models/ subdirectory.
    src=root/'replay_source/models'
    src.mkdir(parents=True)
    for f in pkg.glob('*.py'):
        shutil.copy2(f,src/f.name)
    paths={}; metadata=[]
    for seed in SEEDS:
        for subset,group in [('base',MODES[:1]),('recurrent',MODES[1:])]:
            d=root/'raw_decode'/seed/subset
            run('q9_eval.py','--repo',src.parent,'--tokenizer',tok,'--stories',a.stories,
                '--checkpoints',*(pkg/(m+'_best.pt') for m in group),'--batch',8,'--device','cpu',
                '--decode','greedy' if seed=='greedy' else 'sample',
                '--seed',(23 if subset=='base' else 0) if seed=='greedy' else int(seed),'--out',d)
            meta=load(d/'summary.json')
            metadata.append(meta)
            for r in meta['models']:
                paths[r['config']['mode'],seed]=d/(r['label']+'.csv')
    (root/'cpu/decode_runs.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    join_decode(root,paths)
    summarize(root,dest)
if __name__=='__main__':
    main()
