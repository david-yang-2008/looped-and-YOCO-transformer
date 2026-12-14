"""Probe the 8 actual calls of Q9 backbones. No updates, no network, no padding."""
import argparse,csv,json,hashlib,sys,math,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

def dump(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['model-dir','tokenizer','checkpoint','stories','out']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--reference',type=Path,help='per-story CSV from q9_eval.py for consistency checks')
    p.add_argument('--batch',type=int,default=6)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--limit',type=int,default=0)
    return p.parse_args()

def read(a,tok):
    raw=json.loads(a.stories.read_text(encoding='utf-8-sig'))
    texts=([r['row']['text'] for r in raw['rows']] if isinstance(raw,dict)
           else [t if isinstance(t,str) else t['text'] for t in raw])
    data={}
    for s in texts:
        key=hashlib.sha256(s.encode('utf-8')).hexdigest()
        ids=tok.encode(s,add_special_tokens=False).ids
        if len(ids)>=160:
            data[key]=ids[-160:]
    return list(data.items())[:a.limit or None]

@torch.inference_mode()
def main():
    a=cli()
    torch.set_num_threads(a.threads)
    sys.path.insert(0,str(a.model_dir.resolve()))
    from models import build_model
    from backbones import rope
    state=torch.load(a.checkpoint,weights_only=True,map_location="cpu")
    cfg=state['config']
    assert hashlib.sha256(a.tokenizer.read_bytes()).hexdigest()==cfg['tokenizer_sha256']
    tok=Tokenizer.from_file(str(a.tokenizer))
    model=build_model(cfg['mode'],ffn_dim=cfg['ffn_dim']).eval()
    model.load_state_dict(state['model'],strict=True)
    print(cfg['mode'],state['step'],flush=True)
    del state
    net=model.backbone
    data=read(a,tok)
    ref={}
    if a.reference:
        with a.reference.open(encoding='utf-8-sig') as f:
            ref={r['story']:r for r in csv.DictReader(f)}
        assert set(ref)=={k for k,_ in data} or (a.limit and all(k in ref for k,_ in data))
    a.out.mkdir(parents=True,exist_ok=False)
    pos=torch.arange(159)
    qpos=pos[-32:]
    mask=pos[None,:]>qpos[:,None]
    block=mask.clone()
    block[:,:96]=True
    # Only the final 32 query rows can be affected by masking. Their 127-token
    # causal prefix is invariant, so reuse its KV while recomputing the tail.
    tests={f'L{i}':{i} for i in range(1,9)}
    tests.update(first4={1,2,3,4},last4={5,6,7,8},all8=set(range(1,9)),clean=set())
    stats,heads,ablations,sims=[],[],[],[]
    t0=time.perf_counter()
    maxerr=0.0
    for off in range(0,len(data),a.batch):
        part=data[off:off+a.batch]
        tokens=torch.tensor([ids for _,ids in part])
        x=tokens[:,:-1]
        y=tokens[:,-32:]
        h0=model.embed(x)
        hidden=[h0]
        kvs,queries,wo_inputs=[],[],[]
        def query(module,args,out):
            queries.append(out)
        def save(module,args,out):
            hidden.append(out[0])
            kvs.append(out[1])
        def proj(module,args):
            wo_inputs.append(args[0][:,-32:])
        handles=[]
        for layer in net.layers:
            handles.extend([layer.wq.register_forward_hook(query),layer.register_forward_hook(save),
                            layer.wo.register_forward_pre_hook(proj)])
        try:
            z=net(h0)
        finally:
            for h in handles:h.remove()
        assert len(hidden)==9 and len(kvs)==len(queries)==len(wo_inputs)==8
        def ce(h):
            out=F.linear(model.norm(h[:,-32:]),model.embed.weight)
            return F.cross_entropy(out.flatten(0,1),y.reshape(-1),reduction='none').view(len(part),32).mean(1)
        clean=ce(z)
        short=ce(net(h0[:,-63:]))
        mid=ce(net(h0[:,-95:]))
        ht=torch.stack([h[:,-32:] for h in hidden],dim=1)
        normal=F.normalize(ht,dim=-1)
        cos=torch.einsum('bntd,bmtd->bnm',normal,normal)/32
        sims.append(cos.double().numpy())
        for idx in range(8):
            layer=net.layers[idx%len(net.layers)]
            q=rope(layer.split_heads(queries[idx])[:,:,-32:],qpos)
            k,v=kvs[idx]
            w=torch.softmax(((q@k.transpose(-1,-2))/math.sqrt(q.shape[-1])).masked_fill(mask,-torch.inf),dim=-1)
            check=(w@v).transpose(1,2).reshape(len(part),32,-1)
            torch.testing.assert_close(check,wo_inputs[idx],atol=1e-5,rtol=1e-4)
            far=w[:,:,:,:96].sum(-1).mean(-1)
            first=w[:,:,:,0].mean(-1)
            lag=(w*(qpos[:,None]-pos[None,:])).sum(-1).mean(-1)
            selfmass=w[:,:,torch.arange(32),qpos].mean(-1)
            up=(ht[:,idx+1]-ht[:,idx]).norm(dim=(1,2))/ht[:,idx].norm(dim=(1,2))
            for b,(key,_) in enumerate(part):
                stats.append(dict(story=key,layer=idx+1,adj_cos=cos[b,idx,idx+1].item(),
                  rel_update=up[b].item(),far=far[b].mean().item(),first=first[b].mean().item(),
                  lag=lag[b].mean().item(),self_mass=selfmass[b].mean().item()))
                for j in range(w.size(1)):
                    heads.append(dict(story=key,layer=idx+1,head=j+1,far=far[b,j].item(),
                      first=first[b,j].item(),lag=lag[b,j].item(),self_mass=selfmass[b,j].item()))
        scores={}
        for name,cut in tests.items():
            start=min(cut,default=1)-1
            h=hidden[start][:,-32:]
            d=kvs[3]
            for idx in range(start,8):
                layer=net.layers[idx%len(net.layers)]
                future=block if idx+1 in cut else mask
                if cfg['mode']=='yoco' and idx>=4:
                    h,_=layer(h,qpos,future,shared=d,norms=net.second_norms[idx-4])
                else:
                    past=tuple(v[:,:,:127] for v in kvs[idx])
                    h,kv=layer(h,qpos,future,past=past)
                    if idx==3: d=kv
            cs=ce(h)
            if not cut:
                torch.testing.assert_close(cs,clean,rtol=0,atol=1e-5)
                maxerr=max(maxerr,(cs-clean).abs().max().item())
            else:scores[name]=(cs-clean).tolist()
        for b,(key,_) in enumerate(part):
            row=dict(story=key,ce32=short[b].item(),ce64=mid[b].item(),ce128=clean[b].item(),**{name:arr[b] for name,arr in scores.items()})
            if ref:
                for col,old in [('ce32','ce32'),('ce64','ce64'),('ce128','ce128'),('last4','mask_cost')]:
                    err=abs(row[col]-float(ref[key][old]))
                    # The legacy pilot used B,V,T cross-entropy on CPU, whose
                    # FP32 reduction order differs slightly from train.py's B*T,V.
                    assert err<0.0004,err
            ablations.append(row)
        print(f'{off+len(part)}/{len(data)}, {time.perf_counter()-t0:.1f}s, max CE check error {maxerr:.2g}',flush=True)
    dump(a.out/'layers_by_story.csv',stats)
    dump(a.out/'heads_by_story.csv',heads)
    dump(a.out/'interventions.csv',ablations)
    c=np.concatenate(sims).mean(0)
    dump(a.out/'cosine.csv',[dict(state='H'+str(i),**{'H'+str(j):r for j,r in enumerate(row)}) for i,row in enumerate(c)])
    meta=dict(mode=cfg['mode'],n=len(data),max_error=maxerr,batch=a.batch,threads=a.threads,torch=str(torch.__version__),
              checkpoint_sha256=hashlib.file_digest(a.checkpoint.open('rb'),'sha256').hexdigest(),
              model_source=hashlib.sha256((a.model_dir/'backbones.py').read_bytes()).hexdigest())
    (a.out/'check.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
if __name__=='__main__':
    main()
