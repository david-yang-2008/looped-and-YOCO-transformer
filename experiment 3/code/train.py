"""Fixed, terminal-weight task-2 protocol. No sweep, model selection or downloads."""
import csv, hashlib, json, math, os, statistics, time
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from model import Model, kv_bytes
from prepare import N, ORIGINAL, sha

HERE = Path(__file__).resolve().parent
HASH = dict(train='fe80487f96b88910e550af8d3327141418811d0f7fe277b28a40b161e85bc9d1',
            validation=ORIGINAL['validation'])

@dataclass(frozen=True)
class Protocol:
    steps:int=5000
    seq:int=512
    batch:int=4
    accum:int=16
    monitor:int=64
    final:int=192

    @property
    def n(self):
        return self.seq*self.batch*self.accum

REAL = Protocol()
TINY = Protocol(4,72,2,2,2,4)
SMALL = dict(dim=32,heads=4,ffn=64,vocab=128)

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def atomic(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    if path.suffix=='.pt':
        torch.save(obj,tmp)
    elif path.suffix=='.csv':
        with tmp.open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(obj[0]))
            w.writeheader()
            w.writerows(obj)
    else:
        tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,ensure_ascii=False),encoding='utf-8')
    os.replace(tmp,path)

def corpus():
    path=HERE/'data'
    if read(path/'meta.json')!=dict(original=ORIGINAL,dtype='<u2',tokens=N,sha256=HASH):
        raise ValueError("Unexpected dataset manifest")
    arrays=[]
    for split,digest in HASH.items():
        f=path/(split+'.bin')
        if f.stat().st_size!=2*N[split] or sha(f)!=digest:
            raise ValueError("Changed length or SHA256: "+split)
        a=np.memmap(f,dtype='<u2',mode='r')
        if a.max()>=32000:
            raise ValueError("Token outside vocabulary")
        arrays.append(a)
    return arrays

def data_batch(a,offset,count,device):
    return torch.from_numpy(a[offset:offset+count+1].astype(np.int64)).to(device)

def update(m,opt,tr,p,step,device):
    m.train()
    x=data_batch(tr,(step-1)*p.n,p.n,device)
    opt.zero_grad(set_to_none=True)
    total=torch.zeros((),device=device)
    for i in range(p.accum):
        n=p.batch*p.seq
        part=x[i*n:(i+1)*n+1]
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            z=m(part[:-1].reshape(p.batch,p.seq))
            loss=F.cross_entropy(z.flatten(0,1),part[1:])
        (loss/p.accum).backward()
        total+=loss.detach()/p.accum
        del z,loss
    grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    value,gn=total.item(),grad.item()
    if not math.isfinite(value):
        raise ArithmeticError("Nonfinite CE")
    if device.type=='cuda':
        torch.cuda.synchronize()
    return value,gn

@torch.no_grad()
def evaluate(m,val,p,device,terminal):
    m.eval()
    start,count=(p.monitor,p.final) if terminal else (0,p.monitor)
    rows=[]
    total=torch.zeros((),device=device)
    for i in range(start,start+count,p.batch):
        x=data_batch(val,i*p.seq,p.batch*p.seq,device)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            z=m(x[:-1].reshape(p.batch,p.seq)).flatten(0,1)
            total+=p.batch*F.cross_entropy(z,x[1:])
            if terminal:
                ce=F.cross_entropy(z,x[1:],reduction='none').view(p.batch,p.seq).mean(1)
                rows.extend(dict(block=j,first_target=j*p.seq+1,last_target=(j+1)*p.seq,ce=v)
                            for j,v in enumerate(ce.tolist(),i))
        del z
    result=total.item()/count
    if not math.isfinite(result) or (terminal and
        abs(result-statistics.mean(r['ce'] for r in rows))>5e-6):
        raise ArithmeticError('Invalid evaluation')
    return result,rows

@torch.inference_mode()
def cache_check(m,val,p,device):
    # Exact persistent tensor bytes, separate from training peak and throughput.
    m.eval()
    ids=data_batch(val,0,p.seq-1,device)[None]
    cache={}
    with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
        m(ids,cache=cache)
    unit=2 if device.type=='cuda' else 4
    expected=kv_bytes(m.arm,p.seq,m.dim,1,unit)
    actual=sum(t.untyped_storage().nbytes() for pair in cache.values() for t in pair)
    if actual!=expected:
        raise AssertionError(f'cache {actual} vs {expected}')
    # Avoid attributing different rounding of BF16 SDPA kernels to cache bugs.
    full=m(ids)[:,-1]
    buf={}
    m(ids[:,:-2],cache=buf)
    m(ids[:,-2:-1],cache=buf)
    last=m(ids[:,-1:],cache=buf)[:,-1]
    err=(full-last).abs().max().item()
    if not math.isfinite(err) or err>0.02:
        raise AssertionError(f'cache logits max error {err}')
    return dict(cache_bytes=actual,cache_element_size=unit,cache_error=err,
                kv_mib_bf16=kv_bytes(m.arm,p.seq,m.dim)/2**20)

def stories64(val):
    # Task 2 probes._examples, skipping the story that crosses the evaluation boundary.
    start=256*512+1
    begin=start if val[start-1]==2 else None
    seen={}
    for stop in np.flatnonzero(val[start:]==2)+start:
        stop=int(stop)
        if begin is not None and stop-begin>=160:
            sid=hashlib.sha256(val[begin:stop].tobytes()).hexdigest()
            seen.setdefault(sid,val[stop-160:stop])
        begin=stop+1
        if len(seen)==64:
            return list(seen),np.stack(list(seen.values())).astype(np.int64)
    raise ValueError("Missing 64-story diagnostic set")

def gradients(m,val,device):
    # Reuse the exact task-2 WO diagnostic, with separate calls even when weights tie.
    ids,chunks=stories64(val)
    m.eval()
    series=[]
    hooks=[]
    def collect(mod,inputs,out):
        series.append((inputs[0].detach(),out))
    for block in m.backbone.layers:
        hooks.append(block.wo.register_forward_hook(collect))
    for block in m.private.values():
        hooks.append(block.register_forward_hook(collect))
    g=torch.zeros(8,m.dim,m.dim,device=device)
    try:
        for t in torch.from_numpy(chunks).to(device).split(2):
            series.clear()
            z=m(t[:,:-1])
            ce=F.cross_entropy(z[:,-32:].flatten(0,1),t[:,-32:].reshape(-1))
            adj=torch.autograd.grad(ce,[y for x,y in series])
            for j,((x,_),dy) in enumerate(zip(series,adj)):
                g[j].addmm_(dy.flatten(0,1).T,x.flatten(0,1),alpha=1/32)
            del z,ce,adj
    finally:
        for h in hooks:
            h.remove()
    if not torch.isfinite(g).all():
        raise ArithmeticError("Nonfinite diagnostic gradients")
    rows=[]
    for l,a,b in zip("ABCD",g[:4].flatten(1),g[4:].flatten(1)):
        rows.append(dict(layer=l,first=a.norm().item(),second=b.norm().item(),
             ratio=(a.norm()/b.norm()).item(),cosine=F.cosine_similarity(a,b,dim=0).item(),
             diff=(a-b).norm().item(),stories_sha256=hashlib.sha256(''.join(ids).encode()).hexdigest()))
    return rows

def protocol_id(p):
    h=hashlib.sha256()
    for name in ['train.py','model.py','replay.py']:
        h.update((HERE/name).read_bytes())
    return ('task3-' if p==REAL else 'SYNTHETIC-')+h.hexdigest()[:16]

def fit(arm,seed,root,arrays,stop,progress,p=REAL):
    """Stop at optimizer boundaries. Serialize metrics inside the checkpoint for crash recovery."""
    if p not in (REAL,TINY):
        raise ValueError('Unknown protocol')
    real=p==REAL
    out=root/f'{arm}_s{seed}'
    out.mkdir(exist_ok=True,parents=True)
    tr,val=arrays
    device=torch.device('cuda' if real else 'cpu')
    gpu=torch.cuda.get_device_name() if real else 'TEST-CPU'
    cfg=dict(arm=arm,seed=seed,protocol=protocol_id(p),**asdict(p),global_batch=p.batch*p.accum,
             precision='bf16' if real else 'test-fp32',gpu=gpu,torch=str(torch.__version__),
             lr=.0003,weight_decay=.01,clip=1.,train_sha256=HASH['train'] if real else 'synthetic',
             validation_sha256=HASH['validation'] if real else 'synthetic')
    config,last,done=out/'config.json',out/'last.pt',out/'done.json'
    if config.exists() and read(config)!=cfg:
        raise ValueError(f'Configuration mismatch at {out}')
    if done.exists():
        result=read(done)
        if (not result.get('success') or any(result.get(k)!=v for k,v in cfg.items())
                or not result.get('files') or any(sha(out/k)!=v for k,v in result['files'].items())):
            raise ValueError(f'Invalid completed run at {out}')
        return result
    if not last.exists() and (out/'metrics.csv').exists():
        raise ValueError(f'Missing checkpoint at {out}')
    atomic(config,cfg)
    torch.manual_seed(seed)
    m=Model(arm,**({} if real else SMALL)).to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'],foreach=False)
    rows=[]
    elapsed=0.
    if last.exists():
        saved=torch.load(last,map_location='cpu',weights_only=True)
        rows=saved['rows']
        if (saved['config']!=cfg or len(rows)!=saved['step'] or len(rows)>p.steps
                or any(r['step']!=j or r['tokens']!=j*p.n for j,r in enumerate(rows,1))):
            raise ValueError('Corrupt or incompatible checkpoint')
        m.load_state_dict(saved['model'])
        opt.load_state_dict(saved['opt'])
        elapsed=saved['elapsed']
        torch.set_rng_state(saved['cpu'])
        if real:
            torch.cuda.set_rng_state(saved['cuda'])
        if rows:
            atomic(out/'metrics.csv',rows)
        del saved
    if real:
        torch.cuda.reset_peak_memory_stats()
    clock=time.monotonic()
    def seconds():
        return elapsed+time.monotonic()-clock
    def save():
        atomic(last,dict(config=cfg,rows=rows,step=len(rows),model=m.state_dict(),opt=opt.state_dict(),
                         cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if real else None,
                         elapsed=seconds()))
        if rows:
            atomic(out/'metrics.csv',rows)
    for step in range(len(rows)+1,p.steps+1):
        if stop():
            save()
            return None
        tic=time.monotonic()
        ce,gn=update(m,opt,tr,p,step,device)
        speed=p.n/(time.monotonic()-tic)
        peak=torch.cuda.max_memory_allocated()/2**20 if real else 0.
        monitor=step in (1,50,250,p.steps) or step%100==0
        valid=evaluate(m,val,p,device,False)[0] if monitor else None
        rows.append(dict(step=step,tokens=step*p.n,train_ce=ce,grad_norm=gn,tokens_per_s=speed,
                         peak_allocated_mib=peak,val_ce=valid,val_ppl=math.exp(valid) if monitor else None))
        if step%250==0 or step==p.steps or step==50:
            save()
        if monitor or step%25==0:
            progress(out.name,step,seconds(),rows[-1])
    if stop():
        return None
    opt.zero_grad(set_to_none=True)
    ce,blocks=evaluate(m,val,p,device,True)
    atomic(out/'blocks.csv',blocks)
    stats=cache_check(m,val,p,device)
    files=['metrics.csv','blocks.csv','weights.pt']
    if real:
        if stop():
            return None
        atomic(out/'gradients.csv',gradients(m,val,device))
        files.append('gradients.csv')
    atomic(out/'weights.pt',dict(config=cfg,model=m.state_dict(),step=p.steps))
    params=sum(v.numel() for v in m.parameters())
    result=dict(**cfg,**stats,success=True,params=params,non_embed=params-m.embed.weight.numel(),
        tokens=p.steps*p.n,final_targets=p.final*p.seq,final_ce=ce,final_ppl=math.exp(ce),
        median_tok_s=statistics.median(r['tokens_per_s'] for r in rows),
        peak_mib=max(r['peak_allocated_mib'] for r in rows),
        clip_rate=sum(r['grad_norm']>1 for r in rows)/len(rows),seconds=seconds(),
        files={k:sha(out/k) for k in files})
    atomic(done,result)
    last.unlink(missing_ok=True)  # only after durable terminal weights and completion marker
    return result

