"""Hold all second-pass K,V at clean values while masking the first four calls."""
from pathlib import Path
import argparse
import csv
import gc
import numpy as np
import torch
from torch.nn import functional as F
from reroute import VAL, HASH, N, CUT, LM, _ce, _examples, select, loss, digest


def finish(model, x, state, source):
    # Replay the exact four sets of keys and values used by a reference forward.
    h = state[3][0][:, -32:]
    d = model.dim // model.heads
    phase = torch.arange(127,159)[:,None] * 10000.**(-torch.arange(0,d,2).float()/d)
    extra = model.backbone.second_norms
    for i in range(4):
        h, _, _, _ = model.backbone.layers[i](
            h, (phase.cos(),phase.sin()), past=None, shared=source[4+i][2:],
            norms=extra[i] if extra is not None else None, local=False, cutoff=0)
    return _ce(F.linear(model.norm(h),model.embed.weight), x, 32)


@torch.inference_mode()
def measure(model, batch, route):
    select(model,route)
    clean, blocked = [], []
    base = loss(model,batch,capture=clean)
    alt = loss(model,batch,blocks={i:CUT for i in range(1,5)},capture=blocked)
    for cap, ref in ((clean,base),(blocked,alt)):
        torch.testing.assert_close(finish(model,batch,cap,cap),ref,rtol=2e-5,atol=2e-5)
    # No activation before query 127 may have changed.
    for a,b in zip(clean[4:],blocked[4:]):
        for k,v in zip(a[2:],b[2:]):
            torch.testing.assert_close(k[:,:, :127],v[:,:, :127],rtol=2e-5,atol=2e-5)
    change_h = finish(model,batch,blocked,clean)-base
    change_kv = finish(model,batch,clean,blocked)-base
    return torch.stack([base,alt-base,change_h,change_kv],dim=1).tolist()


def main(args):
    assert digest(args.validation)==VAL
    names, x, kind, _ = _examples(np.memmap(args.validation,mode='r',dtype='<u2'),512)
    assert kind=='heldout_stories' and len(set(names))==512
    x=torch.from_numpy(x[256:256+N])
    with args.out.open('x',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','weights','route','ce','first4','h_only','kv_only'])
        for trained in ('loop','yoco'):
            path = args.weights / (trained+'_best.pt')
            assert digest(path)==HASH[trained]
            state = torch.load(path,map_location='cpu',weights_only=True,mmap=True)
            assert state['step']==1000 and state['config']['seed']==9
            with torch.device('meta'):
                model=LM(trained)
            model.load_state_dict(state['model'],assign=True)
            model.eval().requires_grad_(False)
            for i in range(0,N,4):
                for route in ('loop','yoco'):
                    for j,row in enumerate(measure(model,x[i:i+4],route)):
                        w.writerow([i+j,trained,route,*[round(v,9) for v in row]])
                f.flush()
                if (i+4)%16==0:
                    print(trained,i+4,flush=True)
            del model,state
            gc.collect()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--validation',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    main(p.parse_args())
