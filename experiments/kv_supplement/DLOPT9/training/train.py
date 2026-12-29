"""Single-device trainer. Fixed 64 x 512 effective batch. Resume by global token index."""
import argparse, csv, hashlib, json, math, os, statistics, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from net import LM, VARIANTS
from probes import probe

ROOT = Path(__file__).resolve().parent
HEAD = "step tokens train_ce grad_norm tokens_per_s peak_allocated_mib val_ce val_ppl".split()
SHA = "bcd04f0eadf90287bd26e1a183ac487d8a141b09b06aecb7725bbdd343640f2e"


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def data_at(path, steps):
    meta = json.loads((path / 'meta.json').read_text(encoding="utf-8-sig"))
    if (meta["dtype"], meta["eos_id"], meta["vocab_size"], meta["tokenizer_sha256"]) != ("<u2", 2, 32000, SHA):
        raise ValueError("Unexpected corpus format or tokenizer")
    arrays = []
    for key in ["train", "validation"]:
        f = path / (key + ".bin")
        if f.stat().st_size != meta[key + "_tokens"] * 2 or digest(f) != meta[key + "_sha256"]:
            raise ValueError(f"{key} size or SHA256 mismatch")
        arrays.append(np.memmap(f, mode="r", dtype="<u2"))
    if len(arrays[0]) < steps * 32768 + 1 or len(arrays[1]) < 256*512 + 161 or meta["train_sha256"] == meta["validation_sha256"]:
        raise ValueError("Not enough unique training/validation tokens, or identical splits")
    return (*arrays, {k:meta[k] for k in ("train_sha256","validation_sha256","tokenizer_sha256")})


def atomic(p, data, binary=False):
    t = p.with_suffix(p.suffix + ".tmp")
    if binary:
        torch.save(data, t)
    else:
        t.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(t, p)


def tensor(a, offset, n, device):
    return torch.from_numpy(a[offset:offset+n+1].astype(np.int64)).to(device)


def loss(model, x, seq, bf):
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=bf):
        z = model(x[:-1].reshape(-1, seq))
        return F.cross_entropy(z.flatten(0, 1), x[1:])


@torch.no_grad()
def validate(m, val, start, count, batch, seq, device, bf):
    m.eval()
    total = torch.zeros((), device=device)
    for i in range(0, count, batch):
        num = min(batch, count-i)
        x = tensor(val, (start+i)*seq, seq*num, device)
        total += num * loss(m, x, seq, bf)
    ce = total.item()/count
    if not math.isfinite(ce):
        raise ValueError("Non-finite validation loss")
    return ce


@torch.inference_mode()
def cache_test(m, val, device):
    m.eval()
    ids = tensor(val, 0, 511, device)[None]
    ref = m(ids)[:, -1].clone()
    c = {}
    m(ids[:, :480], cache=c)
    for i in range(480, 512):
        out = m(ids[:, i:i+1], cache=c)[:, -1]
    err = (ref-out).abs().max().item()
    if not math.isfinite(err) or err > 0.02 or len(c) != m.kv_groups:
        raise ValueError(f"Incremental logits or cache failed: {err}, {len(c)}")
    mib = sum(x.numel()*x.element_size() for kv in c.values() for x in kv)/2**20
    del c
    rates = []
    for _ in range(3):
        c = {}
        m(ids[:, :128], cache=c)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        tic = time.perf_counter()
        for i in range(128,192):
            m(ids[:, i:i+1], cache=c)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        rates.append(64/(time.perf_counter()-tic))
    return dict(kv_mib_fp32=mib, decode_tok_s=statistics.median(rates), cache_max_err=err)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant', choices=VARIANTS, required=True)
    p.add_argument('--seed',type=int,default=9)
    p.add_argument('--steps',type=int,default=5000)
    p.add_argument('--batch',type=int,default=4,choices=[1,2,4,8,16,32,64])
    p.add_argument('--data',type=Path)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--tiny',action='store_true',help='CPU synthetic integration test only, never for results')
    a = p.parse_args()
    if a.steps < 1:
        p.error("Steps must be positive")
    run = a.run.resolve()
    run.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    if a.tiny:
        rng = np.random.default_rng(42)
        tr = rng.integers(3,128,128*a.steps+1,dtype=np.uint16)
        val = rng.integers(3,128,1608,dtype=np.uint16)
        val[200::201] = 2
        info, seq, global_batch, device, bf = {"test":True}, 32, 4, torch.device("cpu"), False
        m = LM(a.variant,dim=32,heads=4,ffn=64,vocab=128)
    else:
        if not a.data or not torch.cuda.is_available():
            p.error("Production needs --data and a CUDA GPU")
        tr,val,info = data_at(a.data,a.steps)
        seq,global_batch,device,bf = 512,64,torch.device("cuda"),torch.cuda.is_bf16_supported()
        m = LM(a.variant)
    m.to(device)
    b = min(a.batch,global_batch)
    acc, n = global_batch//b, seq*global_batch
    cfg = dict(variant=a.variant, seed=a.seed, steps=a.steps, seq=seq, global_batch=global_batch,
               lr=0.0003, precision="bf16" if bf else "fp32", version=1, **info)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], foreach=False)
    last,log,config = run/"last.pt",run/"metrics.csv",run/"config.json"
    if config.exists() and json.loads(config.read_text(encoding="utf-8")) != cfg:
        raise ValueError("Configuration changed. Choose a new run directory.")
    atomic(config,cfg)
    if (run/"done.json").is_file():
        print("Already completed"); return
    (run/"paused.json").unlink(missing_ok=True)
    start,best,elapsed = 0,math.inf,0.
    if last.exists():
        state = torch.load(last,map_location='cpu',weights_only=True)
        if state['config'] != cfg:
            raise ValueError('Checkpoint mismatch')
        m.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        start,best,elapsed = state["step"],state["best"],state["elapsed"]
        del state
    params=sum(p.numel() for p in m.parameters())
    sysinfo = dict(params=params,non_embed=params-m.embed.weight.numel(),depth=m.depth,kv_groups=m.kv_groups,
                   gpu=torch.cuda.get_device_name() if not a.tiny else "CPU test",torch=str(torch.__version__))
    print(cfg,sysinfo,"resume",start,"batch",b,"accum",acc,flush=True)
    atomic(run/"device.json",dict(**sysinfo,batch=b,accum=acc,uuid=os.getenv('CUDA_VISIBLE_DEVICES')))
    old=[]
    if log.exists():
        with log.open(encoding="utf-8") as f:
            old=[r for r in csv.DictReader(f) if r.get("step","").isdigit() and int(r["step"])<=start]
    if [int(r["step"]) for r in old]!=list(range(1,start+1)):
        raise ValueError("Missing or duplicate checkpoint log rows")
    tmp = log.with_suffix('.csv.tmp')
    with tmp.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,HEAD); w.writeheader(); w.writerows(old)
    os.replace(tmp,log)
    clock=time.perf_counter()
    if not a.tiny:
        torch.cuda.reset_peak_memory_stats()
    with log.open('a',newline="",encoding="utf-8") as f:
        wr=csv.writer(f)
        for step in range(start+1,a.steps+1):
            m.train()
            tic=time.perf_counter()
            buf=tensor(tr,(step-1)*n,n,device)
            opt.zero_grad(set_to_none=True)
            tot=torch.zeros((),device=device)
            for k in range(acc):
                part=buf[k*b*seq:(k+1)*b*seq+1]
                ce=loss(m,part,seq,bf)
                (ce/acc).backward()
                tot+=ce.detach()/acc
            g=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            value,gn=tot.item(),g.item()
            if not math.isfinite(value):
                raise ValueError("Non-finite training loss")
            if not a.tiny:
                torch.cuda.synchronize()
            speed=n/(time.perf_counter()-tic)
            peak=0 if a.tiny else torch.cuda.max_memory_allocated()/2**20
            evaluate=step in (1,50,250,a.steps) or step%100==0
            v=ppl=None
            if evaluate:
                v=validate(m,val,0,4 if a.tiny else 64,b,seq,device,bf)
                ppl=math.exp(v)
                if v<best:
                    best=v
                    atomic(run/"best.pt",dict(config=cfg,model=m.state_dict(),step=step,ce=v),True)
            wr.writerow([step,step*n,value,gn,speed,peak,v,ppl]); f.flush()
            if evaluate or step%10==0:
                print(f"step={step}/{a.steps} train={value:.5f} grad={gn:.4f} tok/s={speed:.0f} peak={peak:.0f}MiB val_ppl={ppl}",flush=True)
            if step in (50,250,1000,2500) and step<a.steps:
                opt.zero_grad(set_to_none=True)
                probe(m,val,run,step)
            pause=(run.parent/"PAUSE").exists()
            if evaluate or pause:
                atomic(last,dict(config=cfg,model=m.state_dict(),optimizer=opt.state_dict(),step=step,best=best,
                                 elapsed=elapsed+time.perf_counter()-clock),True)
            if pause:
                atomic(run/"paused.json",dict(step=step)); return
    opt.zero_grad(set_to_none=True)
    train_seconds=elapsed+time.perf_counter()-clock
    final=validate(m,val,4 if a.tiny else 64,8 if a.tiny else 192,b,seq,device,bf)
    bench=cache_test(m,val,device)
    probe(m,val,run,a.steps,final=True)
    with log.open(encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    result=dict(**cfg,**sysinfo,**bench,tokens=a.steps*n,final_ce=final,final_ppl=math.exp(final),
                best_ppl=math.exp(best),median_tok_s=statistics.median(float(r['tokens_per_s']) for r in rows),
                peak_mib=max(float(r['peak_allocated_mib']) for r in rows),
                clip_rate=sum(float(r['grad_norm'])>1.0 for r in rows)/len(rows),seconds=train_seconds,success=True)
    atomic(run/"done.json",result)
    print("DONE",result,flush=True)


if __name__ == '__main__':
    main()
