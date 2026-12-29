"""Story-paired tests of front/back prefix sensitivity. No checkpoint required."""
import argparse
import csv
from pathlib import Path
import random

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'experiments' / 'kv_reuse_5000' / 'seed9'
MODELS = ('std8', 'loop_norm', 'yoco', 'replay', 'loop', 'yoco_tied',
          'local_first', 'local_last', 'local_all')
PAIRS = [('loop_norm','std8'), ('yoco','loop_norm'), ('replay','loop_norm'),
         ('yoco','std8'), ('replay','std8'), ('replay','yoco'),
         ('loop','std8'), ('yoco_tied','loop'), ('loop_norm','loop'),
         ('local_last','local_first'), ('local_first','local_all'),
         ('local_last','local_all')]


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def draws(n):
    # Same resampling convention as tables 6 and 7 of the previous report.
    rng = random.Random(966)
    return np.array([rng.choices(range(n), k=n) for _ in range(5000)], dtype=np.int32)


def summary(x, ix):
    x = np.asarray(x, dtype=float)
    assert x.ndim == 1 and np.isfinite(x).all() and len(x) == ix.shape[1]
    lo, hi = np.quantile(x[ix].mean(axis=1), [.025,.975])
    cut = int(round(len(x) * .10))
    loo = (x.sum() - x) / (len(x) - 1)
    return dict(n=len(x), mean=x.mean(), lo=lo, hi=hi, npos=int((x>0).sum()),
                median=np.median(x), trimmed=np.sort(x)[cut:-cut].mean(),
                loo_min=loo.min(), loo_max=loo.max())


def stats(src, ix, pairs):
    result = []
    for name, values in src.items():
        for metric, x in values.items():
            result.append(dict(group=name, metric=metric, **summary(x,ix)))
    for high, low in pairs:
        for k, x in src[high].items():
            result.append(dict(group=high+'-'+low, metric=k, **summary(x-src[low][k],ix)))
    return result


def gap(a,b):
    return dict(front=a, back=b, gap=b-a, absolute=np.abs(b-a))


def formal():
    cells = {m:{} for m in MODELS}
    for r in read(DATA / 'interventions.csv'):
        m = r['variant']
        if m not in cells:
            continue
        assert int(r['step']) == 5000 and r['story'] not in cells[m]
        cells[m][r['story']] = r
    ids = sorted(cells['std8'])
    assert len(ids)==256 and all(sorted(z)==ids for z in cells.values())
    ix = draws(len(ids))
    data = {}
    att = {m:np.full((256,8), np.nan) for m in MODELS}
    lookup = {key:j for j,key in enumerate(ids)}
    for r in read(DATA/'layers.csv'):
        if int(r['step'])==5000 and r['variant'] in att:
            a=att[r['variant']]
            i,j=lookup[r['story']],int(r['layer'])-1
            assert np.isnan(a[i,j])
            a[i,j]=float(r['far'])
    for m, sample in cells.items():
        def col(key):
            return np.array([float(sample[s][key]) for s in ids])
        a,b = col('first4'), col('last4')
        np.testing.assert_allclose(b,col('L5_8'),atol=1e-7)
        np.testing.assert_allclose(b-a,col('late_minus_early'),atol=1e-6)
        layers = np.stack([col('L'+str(j)) for j in range(1,9)])
        edge = layers[7]-layers[3]
        other = layers[4:7].sum(0)-layers[:3].sum(0)
        nonadd = (b-layers[4:].sum(0)) - (a-layers[:4].sum(0))
        np.testing.assert_allclose(edge+other+nonadd,b-a,atol=1e-10)
        mass = att[m][:,4:].mean(1) - att[m][:,:4].mean(1)
        data[m] = dict(**gap(a,b), edge=edge, other=other, nonadd=nonadd,
                       single_sum=edge+other, attn_diff=mass, all8=col('all8'),
                       decomp_interaction=col('all8')-a-b,
                       last_minus_first_at_end=layers[7]-layers[4],
                       **{f'L{i+1}':v for i,v in enumerate(layers)})
    for name in ('yoco','replay'):
        g = data[name]['gap']
        print('Strict within-story ordering',name,
              int(((g>data['loop_norm']['gap']) & (g<data['std8']['gap'])).sum()),'/ 256')
    return stats(data,ix,PAIRS)


def early():
    sources = HERE.parent / 'early' / 'results'
    data = {}
    for m in ('std8','loop','yoco'):
        rows = sorted([r for r in read(sources/f'new_{m}.csv') if int(r['cut'])==96],
                      key=lambda r:int(r['id']))
        assert [int(r['id']) for r in rows]==list(range(256))
        data[m] = dict(ce=np.array([float(r['ce']) for r in rows]),
                       **gap(*[np.array([float(r[k]) for r in rows]) for k in ('first4','last4')]))
    return stats(data,draws(256),[('loop','std8'),('yoco','loop'),('yoco','std8')])


def switched():
    rows = list(read(HERE/'reroute.csv'))
    assert len(rows)==384
    data,pairs={},[]
    for train in ('loop','yoco'):
        for mode in ('loop','yoco','replay'):
            part = sorted((r for r in rows if r['weights']==train and r['route']==mode),
                          key=lambda r:int(r['id']))
            assert [int(r['id']) for r in part]==list(range(64))
            vals = {k:np.array([float(r[k]) for r in part]) for k in ('ce','first4','last4')}
            if train==mode:
                ref = [r for r in read(HERE.parent/'early'/'results'/f'new_{train}.csv')
                       if int(r['cut']) == 96]
                ref.sort(key=lambda r:int(r['id']))
                for k,v in vals.items():
                    np.testing.assert_allclose(v,[float(r[k]) for r in ref[:64]],atol=2e-5)
            name=train+'_'+mode
            data[name] = dict(ce=vals['ce'], **gap(vals['first4'],vals['last4']))
            if mode!='loop':
                pairs.append((name, train+'_loop'))
    return stats(data,draws(64),pairs)


def patched():
    rows = list(read(HERE/'patch_kv.csv'))
    original = {(r['weights'],r['route'],r['id']):r for r in read(HERE/'reroute.csv')}
    assert len(rows)==256
    data, pairs = {}, []
    for train in ('loop','yoco'):
        for mode in ('loop','yoco'):
            part = sorted((r for r in rows if r['weights']==train and r['route']==mode),
                          key=lambda r:int(r['id']))
            assert [int(r['id']) for r in part]==list(range(64))
            for k in ('ce','first4'):
                np.testing.assert_allclose([float(r[k]) for r in part],
                    [float(original[train,mode,r['id']][k]) for r in part],atol=2e-5)
            both,h,kv = [np.array([float(r[k]) for r in part])
                           for k in ('first4','h_only','kv_only')]
            data[train+'_'+mode] = dict(both=both,h_only=h,kv_only=kv,residual=both-h-kv,
                                         restore_kv=both-h,restore_h=both-kv)
        pairs.append((train+'_yoco', train+'_loop'))
    return stats(data,draws(64),pairs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True,help='directory for computed statistics')
    p.add_argument('--formal-only',action='store_true')
    opt=p.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    jobs=[formal] if opt.formal_only else [formal,early,switched,patched]
    for job in jobs:
        rows=job()
        file=opt.out/(job.__name__+'.csv')
        with file.open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        print(file)
        for r in rows:
            if r['metric']=='gap':
                print(f"{r['group']:30s} {r['mean']:+.5f} [{r['lo']:+.5f}, {r['hi']:+.5f}]")

if __name__=='__main__':
    main()
