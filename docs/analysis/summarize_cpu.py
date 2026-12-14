"""Rebuild the comparison tables without model weights. Run from any directory."""
import csv, json, math, statistics, argparse
from pathlib import Path
import numpy as np

MODES = ('standard','loop','yoco')
SEEDS = ('greedy','23','24','25')
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def avg(rows,col):
    return statistics.mean(float(r[col]) for r in rows)
def join_decode(root, paths):
    """paths = {(mode,seed):path to a raw q9_eval.py model CSV}."""
    rows=[]
    for m in MODES:
        for seed in SEEDS:
            for r in read(paths[m,seed]):
                item=dict(model=m,policy='greedy' if seed=='greedy' else 'top_p',seed='' if seed=='greedy' else seed)
                item.update({k:r[k] for k in ('story','n_tokens','length','early_eos','rep4','gold_rep4','generated_ids')})
                rows.append(item)
    write(root/'decode.csv',rows)

def summarize(root, out):
    out.mkdir(exist_ok=True,parents=True)
    ck=load(root/'cpu/checkpoints.json')
    valid=read(root/'cpu/validation.csv')
    wins=read(root/'cpu/validation_windows.csv')
    caches=read(root/'cpu/cache.csv')
    timing=read(root/'cpu/timing.csv')
    decode=read(root/'decode.csv')
    assert (len(valid),len(wins),len(caches),len(timing),len(decode))==(3,48,15,27,924)
    full={}; values={}; examples={}; stats=[]
    for m in MODES:
        for s in SEEDS:
            rows=[r for r in decode if r['model']==m and (r['seed'] or 'greedy')==s]
            assert len(rows)==len(set(r['story'] for r in rows))==77
            full[m,s]=set()
            for r in rows:
                k=r['story']
                ids=json.loads(r['generated_ids'])
                assert len(ids)==int(r['length'])<=64 and 2 not in ids
                assert int(r['early_eos'])==int(len(ids)<64)
                assert examples.setdefault(k,(r['n_tokens'],r['gold_rep4']))==(r['n_tokens'],r['gold_rep4'])
                if len(ids)==64:
                    rep=1-len(set(zip(ids,ids[1:],ids[2:],ids[3:])))/61
                    assert abs(rep-float(r['rep4']))<1e-10
                    full[m,s].add(k)
                    values[m,s,k]=rep
                else:
                    assert not r['rep4']
            stats.append(dict(model=m,policy=rows[0]['policy'],seed=rows[0]['seed'],n=len(rows),
                  full64=len(full[m,s]),early_eos=77-len(full[m,s]),mean_length=avg(rows,'length'),
                  rep4_full_only=statistics.mean(values[m,s,k] for k in full[m,s])))
    shared=set.intersection(*full.values())
    greedy=set.intersection(*(full[m,'greedy'] for m in MODES))
    assert len(examples)==77 and shared
    (out/'cpu_eval').mkdir(exist_ok=True)
    write(out/'cpu_eval/generation_counts.csv',stats)
    layers=[];summary=[];pairstats=[];stories=[];speed=[];measure={};val_curve={};loss_curve={}
    for m in MODES:
        a=root/'layers'/m
        p=a/'probe'
        g=a/'gradient'
        probe=load(p/'check.json')
        grad=load(g/'gradient_summary.json')
        assert probe['checkpoint_sha256']==grad['checkpoint_sha256']==ck[m]['sha256']
        assert probe['max_error']<1e-5
        context={r['story']:r for r in read(p/'interventions.csv')}
        assert set(context)==set(examples)
        layer=read(p/'layers_by_story.csv')
        head=read(p/'heads_by_story.csv')
        gd=read(g/'gradient_by_depth.csv')
        gs=read(g/'gradient_by_story.csv')
        assert len(layer)==616 and len(head)==4928 and len(gs)==693 and len(gd)==9
        assert max(abs(float(r['ce'])-float(context[r['story']]['ce128'])) for r in gs)<1e-5
        for d in range(1,9):
            arr=[r for r in layer if int(r['layer'])==d]
            assert len(arr)==77 and {r['story'] for r in arr}==set(examples)
            gradrow=next(r for r in gd if int(r['layer'])==d)
            item=dict(model=m,depth=d,physical_layer=(d-1)%4+1 if m!='standard' else d,
                      kv_from_depth=4 if m=='yoco' and d>4 else d,n=len(arr))
            item.update({c:avg(arr,c) for c in ('adj_cos','rel_update','far','first','lag','self_mass')})
            item.update(mask_delta_ce=avg(context.values(),f'L{d}'),
                        grad_far_share=float(gradrow['far_share_mean']),
                        grad_near_share=float(gradrow['near_share_mean']),
                        grad_query_share=float(gradrow['query_share_mean']))
            layers.append(item)
        for k in sorted(context):
            r=context[k]
            item=dict(model=m,story=k,n_tokens=examples[k][0])
            item.update({c:float(r[c]) for c in ['ce32','ce64','ce128','first4','last4','all8']})
            item.update(gain=item['ce32']-item['ce128'],late_minus_early=item['last4']-item['first4'],
                        gold_rep4=float(examples[k][1]),greedy_common=int(k in greedy),all_common=int(k in shared),
                        greedy_rep4=values.get((m,'greedy',k),''),
                        sample_rep4=statistics.mean(values[m,s,k] for s in SEEDS[1:]) if k in shared else '')
            stories.append(item)
            measure[m,k]=item
        tr=read(root.parent/(m+'.csv'))
        assert len(tr)==1000 and int(tr[-1]['tokens'])==32768000
        v=next(r for r in valid if r['model']==m)
        assert int(tr[-1]['step'])==int(v['step'])==1000
        assert abs(float(v['trained_ppl'])-float(tr[-1]['val_ppl']))<1e-5
        assert abs(math.exp(avg([r for r in wins if r['model']==m],'ce'))-float(v['cpu_ppl']))<1e-9
        for step,r in enumerate(tr,1):
            assert int(r["step"])==step and int(r["tokens"])==step*32768
            loss=loss_curve.setdefault(step,dict(step=r['step'],tokens=r['tokens']))
            loss[m+'_train_ce']=r['train_ce']
            if r['val_ppl'].strip():
                curve=val_curve.setdefault(int(r['step']),dict(step=r['step'],tokens=r['tokens']))
                curve[m+'_ppl']=r['val_ppl']
        for pref in (32,128,256):
            ts=[r for r in timing if r['model']==m and int(r['prefix'])==pref]
            assert len(ts)==3
            t=[float(r['tokens_per_s']) for r in ts]
            speed.append(dict(model=m,prefix=pref,rounds=len(t),tokens_per_s_median=statistics.median(t),
                              tokens_per_s_min=min(t),tokens_per_s_max=max(t),
                              prefill_ms_median=statistics.median(float(r['prefill_ms']) for r in ts)))
        c=next(r for r in caches if r['model']==m and r['length']=='512')
        overview=dict(model=m,params=v['params'],step=v['step'],train_tokens=tr[-1]['tokens'],
              log_val_ppl=tr[-1]['val_ppl'],cpu_targets=v['n_tokens'],cpu_ce=v['cpu_ce'],cpu_ppl=v['cpu_ppl'],
              cpu_minus_log_ppl=float(v['cpu_ppl'])-float(tr[-1]['val_ppl']),kv_mib_512=c['cache_mib'],
              tok_per_s_prefix128=speed[-2]['tokens_per_s_median'],n_context=len(examples))
        overview.update({col:avg([measure[m,k] for k in examples],col)
                          for col in ('ce32','ce64','ce128','gain','first4','last4','all8','late_minus_early')})
        overview.update(n_greedy_common=len(greedy),greedy_rep4_greedy_common=avg([measure[m,k] for k in greedy],'greedy_rep4'),
                        n_all_common=len(shared))
        for col in ('greedy_rep4','sample_rep4','gold_rep4'):
            overview[col+'_all_common']=avg([measure[m,k] for k in shared],col)
        summary.append(overview)
    assert len(val_curve)==41 and all(len(r)==5 for r in val_curve.values())
    def interval(name,left,right,sample,func):
        vals=np.asarray([func(k) for k in sorted(sample)],dtype=np.float64)
        boot=np.random.default_rng(966).choice(vals,size=(10000,len(vals)),replace=True).mean(axis=1)
        lo,hi=np.quantile(boot,[.025,.975])
        pairstats.append(dict(metric=name,left=left,right=right,n=len(vals),mean_diff=vals.mean(),
                              ci025=lo,ci975=hi))
    for m in MODES:
        interval('late_minus_early',m+'.last4',m+'.first4',examples,lambda k:measure[m,k]['late_minus_early'])
    for u,v in (('loop','standard'),('yoco','standard'),('yoco','loop')):
        for col in ('ce128','gain','first4','last4','all8','late_minus_early','greedy_rep4','sample_rep4'):
            sample=shared if col.endswith('rep4') else examples
            interval(col,u,v,sample,lambda k:measure[u,k][col]-measure[v,k][col])
        interval('greedy_minus_sample_rep4',u,v,shared,lambda k: (measure[u,k]['greedy_rep4']-measure[v,k]['greedy_rep4'])
                    -(measure[u,k]['sample_rep4']-measure[v,k]['sample_rep4']))
    details=out/'cpu_eval'
    details.mkdir(exist_ok=True)
    write(out/'comparison.csv',summary)
    write(out/'training_loss.csv',list(loss_curve.values()))
    write(out/'validation_ppl.csv',list(val_curve.values()))
    for name,rows in [('by_story',stories),('paired',pairstats),
                     ('layer_summary',layers),('timing_summary',speed)]:
        write(details/(name+'.csv'),rows)
    print(f'Checked {len(valid)} checkpoints, {len(wins)} windows, {len(decode)} generations. '
          f'Paired sample sizes: context {len(examples)}, greedy {len(greedy)}, matched decoding {len(shared)}.')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]/'experiments'/'cpu_eval')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    summarize(args.root,args.out or Path('recomputed'))
