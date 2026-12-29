"""Recompute the selection of Replay, layer probes and *theoretical* WS costs.

Usage from the repository root: python report/allocation.py --out results/allocation
No checkpoints or internet access needed. Requires NumPy and Python >=3.10.
"""
from pathlib import Path
import argparse
import csv
import math
import random

import numpy as np

BASE = Path(__file__).resolve().parents[1] / 'experiments' / 'kv_reuse_5000'
REP = 'probes/representations'
TAGS = ('loop_norm', 'yoco', 'replay')
STEPS = (50,250,1000,2500,5000)
BLOCKS = 'ABCD'


def source(name):
    with (BASE/name).open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def save(out, name, rows):
    with (out/(name+'.csv')).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def baseline(out):
    runs = {(r['variant'],int(r['seed'])):r for r in source('runs.csv')}
    assert len(runs)==22
    seeds = (9,19,29)
    rows = []
    for m in TAGS:
        p = [float(runs[m,s]['final_ppl']) for s in seeds]
        for s in seeds:
            r = runs[m,s]
            assert (int(r['params']),int(r['depth']),int(r['tokens']),int(r['steps'])) == (33169920,8,163840000,5000)
            assert int(r['kv_groups'])==(8 if m=='loop_norm' else 4)
            assert math.isclose(math.exp(float(r['final_ce'])),float(r['final_ppl']),rel_tol=2e-6)
            if m!='replay':
                assert float(runs['replay',s]['final_ppl']) < float(r['final_ppl'])
        rows.append(dict(model=m,seed9=p[0],seed19=p[1],seed29=p[2],mean=np.mean(p)))
    save(out,'quality',rows)
    print('PPL means:',[round(float(x['mean']),4) for x in rows])


def prefix(out):
    raw = {}
    for row in source('seed9/interventions.csv'):
        if row['variant'] not in TAGS+('std8',):
            continue
        assert row['step']=='5000'
        by_story = raw.setdefault(row['variant'],{})
        assert row['story'] not in by_story
        by_story[row['story']] = [float(row[f'L{i}']) for i in range(1,9)]
    ids = sorted(raw['replay'])
    assert len(ids)==256 and all(sorted(s)==ids for s in raw.values())
    samples = {m:np.array([d[i] for i in ids]).reshape(256,2,4) for m,d in raw.items()}
    # Same story ordering in all contrasts. Per-call effects are never summed
    # to predict the loss of a joint intervention.
    rng = random.Random(966)
    ix = np.array([rng.choices(range(256),k=256) for _ in range(5000)])
    rows = []

    def paired(metric, model, scope, x):
        assert x.shape==(256,) and np.isfinite(x).all()
        lo,hi=np.quantile(x[ix].mean(1),[.025,.975])
        rows.append(dict(metric=metric,model=model,scope=scope,mean=x.mean(),
                         lo=lo,hi=hi,positive=int((x>0).sum()),n=len(x)))

    margins = {}
    for m,z in samples.items():
        ab,cd = z[:,:,:2].mean(2),z[:,:,2:].mean(2)
        margins[m]=z[:,:,2]-ab
        for t in (0,1):
            for j in range(4):
                paired('single_ce',m,BLOCKS[j]+str(t+1),z[:,t,j])
            paired('CD_minus_AB',m,t+1,cd[:,t]-ab[:,t])
            paired('C_minus_AB',m,t+1,margins[m][:,t])
        paired('C_minus_AB',m,'both_mean',margins[m].mean(1))
    for m in TAGS[:2]:
        paired('C_minus_AB','replay-'+m,'both_mean',(margins['replay']-margins[m]).mean(1))

    # Independent output-distribution check, paired to the same prefix masks.
    aux = {(r['story'],int(r['layer'])):r for r in source('probes/attention/attention_by_story.csv')
           if r['variant']=='replay'}
    assert len(aux)==8*256
    def load(col):
        return np.array([[float(aux[i,l][col]) for l in range(1,9)] for i in ids]).reshape(256,2,4)
    kl = load('kl')
    np.testing.assert_allclose(load('delta_ce'),samples['replay'],atol=5e-5)
    for tag,z in (('kl',kl),('ce',samples['replay'])):
        a,b = z[:,:,:2].mean(2),z[:,:,2:].mean(2)
        for k,v in [('AB',a),('CD',b),('CD_minus_AB',b-a)]:
            paired(tag+'_'+k,'replay','both_mean',v.mean(1))
    save(out,'prefix',rows)
    for r in rows:
        if r['model'].startswith('replay') or r['scope']=='both_mean':
            print(r['model'], r['metric'], r['scope'], *(round(float(r[k]),6) for k in ('mean','lo','hi')),r['positive'])


def stats(r):
    rho = float(r['cosine'])
    ratio = float(r['norm_first'])/float(r['norm_second'])
    if 'norm_ratio' in r:
        assert math.isclose(ratio,float(r['norm_ratio']),rel_tol=1e-6)
    turn = math.degrees(math.atan2(math.sqrt(1-rho*rho),ratio+rho))
    return ratio,rho,turn


def projection(out):
    raw = {(r['variant'],r['physical'],r['group']):r for r in source(REP+'/gradients.csv')
           if r['physical'] in BLOCKS and r['group'] in ('o','q','ffn')}
    rows=[]
    for block in BLOCKS:
        for group in ('o','q','ffn'):
            r=raw['replay',block,group]
            assert int(r['n_batches'])==32
            ratio,rho,turn=stats(r)
            rows.append(dict(block=block,group=group,ratio=ratio,cos=rho,turn_deg=turn,
                             ratio_without_kv_path=float(r['norm_h4_path'])/float(r['norm_second'])))
    save(out,'gradient64',rows)
    small = {(int(r['batch']),r['physical'],r['group']):r for r in source(REP+'/gradient_batches.csv')
             if r['variant']=='replay' and r['physical'] in BLOCKS and r['group'] in ('o','q','ffn')}
    keys=set()
    checks=[]
    for batch in range(1,33):
        part={(b,g):small[batch,b,g] for b in BLOCKS for g in ('o','q','ffn')}
        pair={(x['story1'],x['story2']) for x in part.values()}
        assert len(pair)==1
        keys.update(next(iter(pair)))
        calc={k:stats(v) for k,v in part.items()}
        a,b,c,d=[calc[k,'o'] for k in BLOCKS]
        checks.append(dict(batch=batch,ab_ratios_larger=int(min(a[0],b[0])>max(c[0],d[0])),
            ab_cos_smaller=int(max(a[1],b[1])<min(c[1],d[1])),
            all_positive=int(min(a[1],b[1],c[1],d[1])>0),
            ab_turn_smaller=int(max(a[2],b[2])<min(c[2],d[2])),
            ab_o_turn_smallest=int(all(calc[k,'o'][2]<min(calc[k,'q'][2],calc[k,'ffn'][2]) for k in 'AB'))))
    assert len(keys)==64
    save(out,'batch_checks',checks)
    print('32 story pairs:',{k:sum(r[k] for r in checks) for k in list(checks[0])[1:]})
    g={(r['variant'],int(r['step']),int(r['layer'])):r for r in source('seed9/gradients.csv')
       if r['group']=='o' and int(r['layer'])>0}
    h={(r['variant'],int(r['step']),int(r['layer'])-4):r for r in source('seed9/fixed8.csv')
       if int(r['layer'])>4 and r['variant'] in TAGS}
    rows=[]
    for m in TAGS:
        for step in STEPS:
            for i,block in enumerate(BLOCKS,1):
                row=h[m,step,i]
                assert int(row['n'])==8
                ratio,rho,turn=stats(g[m,step,i])
                rows.append(dict(model=m,step=step,block=block,ratio=ratio,cos=rho,
                                 turn_deg=turn,hidden_cos=float(row['h_cos'])))
    save(out,'trajectory8',rows)


def budget(out):
    rows=[]
    for name,window,split in [('R','', ''), ('W','AB',''), ('S','','AB'),
                              ('WS','AB','AB'), ('D','AB','CD'), ('C','CD','')]:
        slots=(4-len(window))*512+len(window)*64
        kv=slots*2*512*2
        extra=len(split)*512**2
        rows.append(dict(arm=name,window=window,split=split,params=33169920+extra,
                         kv_slots=slots,kv_BF16_MiB=kv/2**20,change_pct=(slots/2048-1)*100,
                         extra_params_pct=100*extra/33169920))
    save(out,'proposed_costs',rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    dest=parser.parse_args().out
    dest.mkdir(parents=True,exist_ok=True)
    for fn in (baseline,prefix,projection,budget):
        fn(dest)
