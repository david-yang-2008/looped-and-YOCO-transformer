"""P0-2 supplementary decomposition of re-normalised attention, without intervention on trained weights."""
from probes_ext import *
from run_controls import baseline,write_csv
from train import atomic
@torch.no_grad()
def main():
    torch.set_num_threads(2)
    dev=torch.device('cuda')
    ref=baseline('yoco')
    out=ROOT.parent/'artifacts/P0-2'
    ids,data=heldout(ROOT.parent/'corpus',ref,dev)
    assert ids==[r['story'] for r in readref('interventions') if r['variant']=='yoco']
    m,checksum=load_model(ROOT.parent/'weights','yoco',ref,dev)
    rows=[]
    for start in range(0,len(ids),8):
        x=data[start:start+8,:-1];c=[]
        m.backbone(m.embed(x),capture=c)
        assert c[4][3] is c[7][3] and c[4][2] is c[7][2]
        for i in (5,8):
            _,q,k,v=c[i-1]
            prev=c[i-2][0][:,-Q:]
            a=q[:,:,-Q:]@k.transpose(-1,-2)/math.sqrt(q.shape[-1])
            a=a.masked_fill(~torch.ones(159,159,dtype=torch.bool,device=dev).tril()[-Q:],-torch.inf)
            early=a[...,:CUT].softmax(-1)@v[:,:,:CUT]
            late=a[...,CUT:].softmax(-1)@v[:,:,CUT:]
            p=a.softmax(-1)[...,:CUT].sum(-1,keepdim=True)
            diff=early-late
            dv=p*diff
            assert torch.allclose(dv,a.softmax(-1)@v-late,atol=1e-5,rtol=1e-5)
            u=dv.transpose(1,2).reshape_as(prev)
            n=norm_batch(u)
            r=norm_batch(prev)
            y=norm_batch(m.backbone.layers[i-5].wo(u))
            for j,sid in enumerate(ids[start:start+8]):
                rows.append(dict(layer=i,story=sid,mean_mass=p[j].mean().item(),
                  conditional_value_gap=diff[j].norm(dim=-1).mean().item(),before_wo=n[j].item(),
                  directional_gain=(y[j]/n[j]).item(),after_wo=y[j].item(),residual=r[j].item(),
                  relative=(y[j]/r[j]).item()))
    write_csv(out/'geometry.csv',rows)
    def geo(vals):return math.exp(sum(map(math.log,vals))/len(vals))
    result={str(i):{key:geo([r[key] for r in rows if r['layer']==i]) for key in rows[0] if key not in ('story','layer')} for i in (5,8)}
    result['ratio']={k:result['8'][k]/result['5'][k] for k in result['5']}
    result['weights']=checksum
    result['description']='Geometric means across 256 stories. Relative = before_wo * directional_gain / residual, using actual within-layer inputs and projections.'
    atomic(out/'geometry.json',result);print(result)
if __name__=='__main__':main()
