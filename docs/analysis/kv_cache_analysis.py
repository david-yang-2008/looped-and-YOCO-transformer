"""CPU validation, exact cache footprint and controlled incremental decoding on Q9."""
import sys,hashlib,csv,math,json,statistics,platform,time, argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
import tokenizers

def save(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--package',type=Path,required=True)
    p.add_argument('--validation',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=['check','time'],default='check')
    a=p.parse_args()
    sys.path.insert(0,str(a.package.resolve()))
    from models import build_model
    torch.set_num_threads(4)
    tok=Tokenizer.from_file(str(a.package/'tokenizer.json'))
    tokenizer_sha=sha(a.package/'tokenizer.json')
    validation_sha=sha(a.validation)
    arr=np.fromfile(a.validation,dtype='<u2',count=8193).astype(np.int64)
    assert len(arr)==8193
    seq=torch.tensor(arr)
    a.out.mkdir(exist_ok=True,parents=True)
    names=['standard','loop','yoco']
    traces=[];windows=[];cache_stats=[];texts=[];scores=[];finger=[];meta={}
    def load(m):
        ck=a.package/(m+'_best.pt')
        state=torch.load(ck,map_location='cpu',weights_only=True,mmap=True)
        cfg=state['config']
        assert cfg['mode']==m and cfg['seq']==512 and state['step']==1000 and cfg['batch']*cfg['world']*cfg['eval_batches']==16
        assert cfg['tokenizer_sha256']==tokenizer_sha and cfg['validation_sha256']==validation_sha
        net=build_model(m,cfg['ffn_dim'])
        net.load_state_dict(state['model'],strict=True)
        return net.eval(),cfg,state['val_ce']
    if a.mode=='time':
        # Teacher force exactly the same new tokens to prevent EOS or generation length confounds.
        # Rotate the order once per round, keep only one model resident at a time.
        for r in range(3):
            for m in names[r:]+names[:r]:
                net,_,_=load(m)
                warm={}
                net(seq[:32][None,:],cache=warm)
                net(seq[32:33][None,:],cache=warm)
                del warm
                for n in [32,128,256]:
                    cache={}
                    t=time.perf_counter()
                    net(seq[:n][None,:],cache=cache)
                    pre=time.perf_counter()-t
                    t=time.perf_counter()
                    for i in range(n,n+64):
                        net(seq[i:i+1][None,:],cache=cache)
                    dur=time.perf_counter()-t
                    traces.append(dict(model=m,round=r+1,prefix=n,batch=1,steps=64,
                                       prefill_ms=pre*1000,decode_seconds=dur,tokens_per_s=64/dur))
                del net
                print(r+1,m,'timing',flush=True)
        save(a.out/'timing.csv',traces)
        return
    for m in names:
        net,cfg,orig=load(m)
        assert str(next(net.parameters()).device)=='cpu'
        finger.append({k:v for k,v in cfg.items() if k!='mode'})
        meta[m]=dict(config=cfg,sha256=sha(a.package/(m+'_best.pt')),step=1000,training_val_ce=orig)
        vals=[]
        for i in range(16):
            x=seq[512*i:512*(i+1)][None,:]
            y=seq[512*i+1:512*(i+1)+1]
            z=net(x)[0]
            ce=F.cross_entropy(z,y).item()
            windows.append(dict(model=m,window=i+1,start_token=i*512,targets=512,ce=ce))
            vals.append(ce)
            del z
        avg=statistics.mean(vals)
        scores.append(dict(model=m,step=1000,params=sum(p.numel() for p in net.parameters()),n_tokens=8192,
            trained_ce=orig,trained_ppl=math.exp(orig),cpu_ce=avg,cpu_ppl=math.exp(avg),
            cpu_minus_trained_ppl=math.exp(avg)-math.exp(orig)))
        for n in [32,64,128,256,512]:
            cache={}
            net(seq[:n-1][None,:],cache=cache)
            last=net(seq[n-1:n][None,:],cache=cache)[0,0]
            direct=net(seq[:n][None,:])[0,-1]
            diff=(direct-last).abs().max().item()
            assert diff<1e-4 and last.argmax()==direct.argmax()
            ts=[t for pair in cache.values() for t in pair]
            assert all(list(k.shape)==[1,8,n,64] for k in ts)
            storage={t.untyped_storage().data_ptr():t.untyped_storage().nbytes() for t in ts}
            cached=sum(storage.values())
            assert cached==sum(t.numel()*t.element_size() for t in ts)==len(cache)*4096*n
            cache_stats.append(dict(model=m,length=n,batch=1,precision='FP32',slots=len(cache),
                cache_bytes=cached,cache_mib=cached/(2**20),max_abs_logit_delta=diff,
                top1_id=last.argmax().item()))
        for text in ['Once upon a time','There was a small dog named Max. One day, Max found a red ball.',
                     'Lily and Tom went to the park. Suddenly, they heard a noise.']:
            ids=tok.encode(text,add_special_tokens=False).ids
            x=torch.tensor([ids])
            cache={};gen=[]
            for _ in range(64):
                nxt=net(x,cache=cache)[0,-1].argmax().item()
                if nxt==2:break
                gen.append(nxt)
                x=torch.tensor([[nxt]])
            texts.append(dict(model=m,prompt=text,generated_tokens=len(gen),early_eos=int(nxt==2),
                           prompt_and_generation=tok.decode(ids+gen)))
        del net
        print(scores[-1],flush=True)
    assert finger[0]==finger[1]==finger[2]
    save(a.out/'validation_windows.csv',windows)
    save(a.out/'validation.csv',scores)
    save(a.out/'cache.csv',cache_stats)
    save(a.out/'examples.csv',texts)
    meta['environment']=dict(python=platform.python_version(),precision='FP32',torch=str(torch.__version__),
        numpy=np.__version__,tokenizers=tokenizers.__version__,threads=torch.get_num_threads(),device='cpu')
    (a.out/'checkpoints.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
if __name__=='__main__':main()
