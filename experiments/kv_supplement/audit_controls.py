"""Batch substitution at fixed PRE-update weights. No optimizer step. Separate from timing."""
import copy, math, statistics, time
import torch
from train import loss, tensor, atomic

OFFSETS=(-50,-25,-10,-5,-1,0,1,5,10,25,50)

def swap(model,tr,step,plan,device,guard,out):
    t=time.perf_counter()
    with torch.random.fork_rng(devices=[device.index] if device.type=='cuda' else []):
        # No dropout or stochastic layers. Neither the optimizer nor the live gradients are touched.
        shadow=copy.deepcopy(model).train()
        sample=[]
        i,j,period={1129:(26348,27071,[322,3078]),2001:(1284,1835,[21478])}[step]
        original=tensor(tr,(step-1)*plan.n,plan.n,device)
        assert original[i:j].cpu().tolist()==(period*((j-i)//len(period)+1))[:j-i]
        for mode,offset in ([('batch',z) for z in OFFSETS]+[(m,z) for m in ('replace_run','replace_sham') for z in (-1,1)]):
            guard.check(60)
            changed=None
            shadow.zero_grad(set_to_none=True)
            u=tensor(tr,(step+offset-1)*plan.n,plan.n,device)
            if mode!='batch':
                left=i if mode=='replace_run' else (i+8192)%plan.n
                right=left+j-i
                patched=original.clone()
                patched[left:right]=u[left:right]
                changed=int((patched!=original).sum().item())
                if not (0 < changed <= right-left == j-i and j-i in (551,723)):
                    raise ValueError('Empty or inconsistent intervention')
                u=patched
            ce=torch.zeros((),device=device)
            h=plan.batch*plan.seq
            k=plan.global_batch//plan.batch
            for micro_idx in range(k):
                val=loss(shadow,u[micro_idx*h:(micro_idx+1)*h+1],plan.seq,device.type=='cuda')
                (val/k).backward()
                ce+=val.detach()/k
            g=torch.nn.utils.clip_grad_norm_(shadow.parameters(),float('inf'),error_if_nonfinite=True)
            sample.append(dict(mode=mode,offset=offset,batch=step+offset,grad_norm=g.item(),train_ce=ce.item(),changed_tokens=changed))
        del shadow
    ref=next(x for x in sample if not x['offset'])
    cmp=[x['grad_norm'] for x in sample if x['offset'] and x['mode']=='batch']
    result=dict(step=step,variant=model.variant,pre_update=step-1,threshold=1.,
                replay_grad=ref['grad_norm'],replay_ce=ref['train_ce'],control_median=statistics.median(cmp),
                control_max=max(cmp),control_clips=sum(x>1 for x in cmp),n_controls=len(cmp),
                observations=sample,run=[i,j],sham_start=(i+8192)%plan.n,seconds=time.perf_counter()-t)
    atomic(out/f'control_{step}.json',result)
    return result
