"""Early-checkpoint diagnostic. Hold weights fixed, change the second-round KV source."""
import argparse
import copy
import csv
import gc
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/kv_supplement'))
from probes_ext import LM, logits, digest
from probes import _ce, _examples

HASH = {'loop': 'ea28f3079ba1dbf87d809f8564cd8319d8d2457d6aa9db6d223161573ab55925',
        'yoco': 'a9d21f2311e5db0dc5d736e04f113c22354d4e99ad9552cb6b6fbc9671a356ca'}
VAL = 'c43b5c3080e7ba19677661d0d94cfee205f859be1af9397768293dedd8174395'
N = 64
CUT = 96


def select(model, route):
    # Only these two attributes control which K,V are read in the second pass.
    # The existence of second_norms and all parameters stay as in training.
    model.backbone.variant = route
    model.backbone.kv_groups = 8 if route == 'loop' else 4


def loss(model, x, **kwargs):
    z, _ = logits(model, x[:, :-1], **kwargs)
    return _ce(z, x, 32)


def masked(model, batch, cap, first, route):
    # Earlier positions are unchanged, as the intervention affects only the last 32 queries.
    h = model.embed(batch[:, 127:159]) if first else cap[3][0][:, -32:]
    d = model.dim // model.heads
    phase = torch.arange(127,159)[:, None] * 10000.**(-torch.arange(0,d,2).float()/d)
    enc = phase.cos(), phase.sin()
    bank = [row[2:] for row in cap[:4]]
    for i in range(0 if first else 4, 8):
        extra = model.backbone.second_norms
        norms = extra[i-4] if i >= 4 and extra is not None else None
        borrowed = None
        if i >= 4 and route != 'loop':
            borrowed = bank[3 if route == 'yoco' else i-4]
        past = tuple(val[:, :, :127] for val in cap[i][2:]) if borrowed is None else None
        h, _, k, v = model.backbone.layers[i%4](
            h, enc, past=past, shared=borrowed, norms=norms, local=False,
            cutoff=CUT if (i < 4) == first else 0)
        if i < 4:
            bank[i] = k, v
    return _ce(F.linear(model.norm(h), model.embed.weight), batch, 32)


@torch.inference_mode()
def probe(model, batch, route, check):
    select(model, route)
    cap = []
    base = loss(model, batch, capture=cap)
    result = [base]
    for first in (True,False):
        alt = masked(model,batch,cap,first,route)
        if check:
            mask = {i:CUT for i in range(1,9) if (i <= 4) == first}
            ref = loss(model, batch[:1], blocks=mask)
            torch.testing.assert_close(ref, alt[:1], rtol=2e-5, atol=2e-5)
        result.append(alt-base)
    if check:
        # Untying a numerical copy without updating it is forward-equivalent.
        duplicate = copy.deepcopy(model.backbone.layers)
        for first in (True,False):
            mask = {i:CUT for i in range(1,9) if (i <= 4) == first}
            alt = loss(model, batch[:1], blocks=mask, split=duplicate)
            torch.testing.assert_close(alt-base[:1],result[1 if first else 2][:1],atol=2e-5,rtol=2e-5)
    return torch.stack(result,dim=1).tolist()


def run(args):
    if digest(args.validation) != VAL:
        raise ValueError("Unexpected validation stream")
    names, x, kind, _ = _examples(np.memmap(args.validation,mode='r',dtype='<u2'),512)
    assert kind == "heldout_stories" and len(set(names)) == 512
    x = torch.from_numpy(x[256:256+N])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x',encoding='utf8',newline='') as f:
        w = csv.writer(f)
        w.writerow(['id','weights','route','ce','first4','last4'])
        for trained in ['loop','yoco']:
            path = args.weights / (trained+'_best.pt')
            if digest(path) != HASH[trained]:
                raise ValueError('Unexpected 1k checkpoint')
            state = torch.load(path,map_location='cpu',weights_only=True,mmap=True)
            assert state['step'] == 1000 and state['config']['seed'] == 9
            with torch.device('meta'):
                model = LM(trained)
            model.load_state_dict(state['model'],assign=True)
            model.eval().requires_grad_(False)
            t = time.monotonic()
            for i in range(0,N,4):
                for route in ['loop','yoco','replay']:
                    for j,row in enumerate(probe(model,x[i:i+4],route,i==0)):
                        w.writerow([i+j,trained,route,*[round(val,9) for val in row]])
                f.flush()
                print(trained,i+4,round(time.monotonic()-t,1),flush=True)
            del model, state
            gc.collect()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--validation',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,default=2)
    torch.set_num_threads((a:=p.parse_args()).threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    run(a)
