"""Single-card launcher. Does not rent, renew, power off or release a machine."""
import argparse, gc, math, os, shutil, signal, sys, time, zipfile, tempfile
from contextlib import contextmanager
from datetime import datetime,timezone
import torch
import report
from train import HERE, REAL, read, atomic, corpus, fit, cache_check, stories64
from model import Model, ARMS

ROOT=HERE/'runs'
RESERVE=20*60
CAP=24.
SEEDS=(9,19,29)
MAIN=('R','W','WS','D','C','S')

def batches(plan):
    # Fully paired seeds first, no metric-dependent choice of arms.
    result=[]
    for seed in SEEDS[:2 if plan=='core' else 3]:
        result.extend([[(a,seed) for a in group] for group in (MAIN[:2],MAIN[2:4],MAIN[4:])])
    if plan=='extra':
        result.append([('F',s) for s in SEEDS])
    return result

def utc(timestamp):
    return datetime.fromtimestamp(timestamp,timezone.utc).isoformat(timespec='seconds')

def budget(rate,hours,used,now):
    if not all(math.isfinite(x) for x in (rate,hours,used)) or min(rate,hours)<=0 or used<0:
        raise ValueError('Invalid rate, total hours or minutes used')
    if rate*hours>CAP+1e-8:
        raise ValueError(f'Planned rental exceeds CNY {CAP}. Reduce the rental before starting.')
    left=3600*hours-60*used-RESERVE
    if not math.isfinite(left) or left<60:
        raise ValueError('Less than 21 minutes including reserve. Pull results instead.')
    return now+left

def check(cpu=False):
    print(sys.version.split()[0],torch.__version__,flush=True)
    if not cpu:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0]<8 or not torch.cuda.is_bf16_supported():
            raise RuntimeError('Select a PyTorch CUDA image with native BF16 on the first device')
        print('cuda:0',torch.cuda.get_device_name(),torch.version.cuda)
        if shutil.disk_usage(HERE).free<2*2**30:
            raise OSError('Insufficient free disk space')
    arrays=corpus()
    ids,_=stories64(arrays[1])
    import hashlib
    if hashlib.sha256(''.join(ids).encode()).hexdigest()!='1eb4f218f35e867ec5411a2771fb529f29579052e14fb70403a3eef4ce94ff74':
        raise ValueError('Mismatch in task-2 validation stories')
    dev='cpu' if cpu else 'cuda'
    torch.manual_seed(9)
    for arm in ARMS:
        m=(Model(arm,dim=128,heads=2,ffn=256,vocab=128) if cpu else Model(arm)).to(dev)
        x=torch.randint(0,128,(2,129) if cpu else (4,512),device=dev)
        with torch.autocast(dev,dtype=torch.bfloat16,enabled=not cpu):
            value=m(x).float().square().mean()
        value.backward()
        if not all(v.grad is not None and torch.isfinite(v.grad).all() for v in m.parameters()):
            raise ValueError('Missing or invalid gradients')
        m.zero_grad(set_to_none=True)
        if not cpu:
            print(arm,cache_check(m,arrays[1],REAL,torch.device(dev)),flush=True)
        with torch.inference_mode():
            c={}
            m(x[:,:90],cache=c)
            torch.testing.assert_close(m(x[:,90:],cache=c),m(x)[:,90:],rtol=.002,atol=.002)
    print('Checked corpus, 64 story IDs, forward/backward and incremental cache.',dev,flush=True)
    return arrays

@contextmanager
def single_writer(root):
    import fcntl  # cloud Linux uses an advisory lock released even after a crash
    with (root/'queue.lock').open('a+') as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Queue is already running')
        yield

def pack(root,target):
    if not root.is_dir() or not list(root.glob('*_s*/config.json')):
        raise ValueError('No run directories to archive')
    with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as f:
        tmp=f.name
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for f in sorted(root.rglob('*')):
            if f.is_file() and f.suffix in {'.json','.csv','.md'} and not f.is_symlink():
                z.write(f,'runs/'+str(f.relative_to(root)).replace('\\','/'))
        for f in sorted(HERE.glob('*.py')):
            z.write(f,'code/'+f.name)
        z.write(HERE/'data/meta.json','code/data/meta.json')
    os.replace(tmp,target)
    print('Packed logs, metrics and code only; preserve *.pt separately:',target,flush=True)

def inspect():
    p=ROOT/'status.json'
    print(p.read_text('utf-8') if p.exists() else 'No status yet.')
    print('completed:',sorted(f.parent.name for f in ROOT.glob('*/done.json')))
    logs=sorted(ROOT.glob('launch-*.log'),key=lambda f:f.stat().st_mtime)
    if logs:
        print('\n'.join(logs[-1].read_text('utf-8',errors='replace').splitlines()[-8:]))
    print('Check the actual billing deadline in the console.')

def estimate(arm,elapsed,progress=0):
    # Minimize sensitivity to startup noise, based on speed only.
    history=elapsed.get(arm,[])
    all_runs=[v for xs in elapsed.values() for v in xs]
    ref=max(history or all_runs or [1200.])
    if not history and arm not in ('R','S'):
        ref*=1.13
    return ref*1.08*(1-progress/REAL.steps)+25

def run(a):
    ROOT.mkdir(exist_ok=True,parents=True)
    with single_writer(ROOT):
        now=time.time()
        cutoff=budget(a.rate,a.hours,a.used_min,now)
        path=ROOT/'session.json'
        if path.exists():
            prev=read(path)
            if (prev['rate'],prev['hours'])!=(a.rate,a.hours):
                raise ValueError('Use original rate/hours for this same lease. See README for a new lease.')
            cutoff=min(cutoff,prev['cutoff'])
            if cutoff<=now:
                raise ValueError('Previous time limit reached. Pull results or review actual lease.')
        atomic(path,dict(rate=a.rate,hours=a.hours,cutoff=cutoff,cutoff_utc=utc(cutoff),
                         reserve_min=RESERVE/60,plan=a.plan,planned_cost=a.rate*a.hours))
        state=ROOT/'status.json'
        def status(phase,**fields):
            now=time.time()
            record=dict(phase=phase,updated_utc=utc(now),cutoff_utc=utc(cutoff),
                        remaining_train_min=round((cutoff-now)/60,2),**fields)
            atomic(state,record)
            print(record,flush=True)
        pause=ROOT/'PAUSE'
        pause.unlink(missing_ok=True)
        for sig in (signal.SIGINT,signal.SIGTERM):
            signal.signal(sig,lambda *_:pause.touch())
        def stop():
            return pause.exists() or time.time()>=cutoff-45
        def progress(run,step,sec,r):
            status('running',run=run,step=step,train_ce=r['train_ce'],grad_norm=r['grad_norm'],
                   tok_s=round(r['tokens_per_s']),projected_run_min=round(sec*REAL.steps/step/60,1))
        status('checking',plan=a.plan)
        try:
            arrays=check()
            groups=batches(a.plan)
            need=sum(not (ROOT/f'{x}_s{s}/done.json').exists() for g in groups for x,s in g)
            if shutil.disk_usage(ROOT).free<need*140_000_000+1_500_000_000:
                raise OSError('Provide 5 GiB free for weights and atomic checkpoints')
            times={}
            for group in groups:
                remaining=[]
                for arm,seed in group:
                    d=ROOT/f'{arm}_s{seed}'
                    if (d/'done.json').exists():
                        r=fit(arm,seed,ROOT,arrays,stop,progress)
                        times.setdefault(arm,[]).append(r['seconds'])
                    else:
                        step=0
                        if (d/'last.pt').exists():
                            step=torch.load(d/'last.pt',map_location='cpu',weights_only=True)['step']
                        remaining.append((arm,seed,step))
                if not remaining:
                    continue
                need=sum(estimate(arm,times,step) for arm,seed,step in remaining)
                if stop() or time.time()+need>cutoff:
                    status('paused_before_group',next=remaining,estimated_min=round(need/60,1))
                    break
                for arm,seed,step in remaining:
                    if stop():
                        status('paused',run=f'{arm}_s{seed}')
                        return
                    gc.collect()
                    torch.cuda.empty_cache()
                    r=fit(arm,seed,ROOT,arrays,stop,progress)
                    if r is None:
                        status('paused',run=f'{arm}_s{seed}')
                        return
                    times.setdefault(arm,[]).append(r['seconds'])
                    report.build(ROOT)
                    status('finished_run',run=f'{arm}_s{seed}',seconds=r['seconds'],ce=r['final_ce'])
            else:
                status('plan_complete',plan=a.plan)
        except Exception as exc:
            status('error',error=str(exc))
            raise
        finally:
            if list(ROOT.glob('*_s*/config.json')):
                report.build(ROOT)
                pack(ROOT,HERE/'results.zip')
            print('Return files, then end the lease in the platform console. No automatic billing stop.')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='cmd',required=True)
    sub.add_parser('check').add_argument('--cpu',action='store_true')
    sub.add_parser('status')
    sub.add_parser('pack')
    p=sub.add_parser('start')
    for key in ('rate','hours','used-min'):
        p.add_argument('--'+key,required=True,type=float)
    p.add_argument('--plan',choices=['core','full','extra'],default='full')
    a=parser.parse_args()
    torch.set_num_threads(2)
    if a.cmd=='check':
        check(a.cpu)
    elif a.cmd=='status':
        inspect()
    elif a.cmd=='pack':
        pack(ROOT,HERE/'results.zip')
    else:
        run(a)

if __name__=='__main__':
    main()

