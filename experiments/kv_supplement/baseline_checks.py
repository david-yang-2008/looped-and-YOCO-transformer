"""Locate long constant or alternating token runs within each original training batch."""
import numpy as np
from run_controls import *
def longest(seq,d):
    hit=seq[d:]==seq[:-d]
    edges=np.flatnonzero(np.diff(hit,prepend=False,append=False)).reshape(-1,2)
    if not len(edges):return d,0,d
    i,j=map(int,edges[(edges[:,1]-edges[:,0]).argmax()])
    return j-i+d,i,j+d
def analyze(folder,dest):
    file=folder/'train.bin'
    if sha(file)!=baseline('yoco')['train_sha256']:raise ValueError('corpus changed')
    x=np.memmap(file,dtype='<u2',mode='r',shape=(5000,32768))
    rows=[]
    for s,line in enumerate(x,1):
        l1,a,b=longest(line,1);l2,c,d=longest(line,2)
        p,i,j=(1,a,b) if l1>=l2 else (2,c,d)
        rows.append(dict(step=s,period1=l1,period2=l2,longest=max(l1,l2),period=p,first=i,stop=j,
                         ids=' '.join(map(str,line[i:i+p])),sequence_first=1+i//512,sequence_last=1+(j-1)//512))
    write_csv(dest/'repetition_by_step.csv',rows)
    metrics={v:{} for v in ['yoco','std8','loop','replay']}
    for row in read_rows(SEED9/'train.csv'):
        if row['variant'] in metrics:metrics[row['variant']][int(row['step'])]=float(row['grad_norm'])
    for row in rows:
        row.update({v:metrics[v][row['step']] for v in metrics})
    result=[]
    for s in (1129,2001):
        ev=rows[s-1]
        result.append(dict(**ev,rank_all=1+sum(r['longest']>ev['longest'] for r in rows),
                           ties=sum(r['longest']==ev['longest'] for r in rows),
                           control_max=max(r['longest'] for r in rows if 0<abs(r['step']-s)<=50)))
    write_csv(dest/'longest10.csv',sorted(rows,key=lambda r:-r['longest'])[:10])
    summary=dict(events=result,median=float(np.median([r['longest'] for r in rows])),
                 protocol='Longest contiguous constant or 2-periodic input substring in each batch of 32,768 tokens. Boundaries between sequences retained for location, not model context. Post hoc.')
    (dest/'repetition.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    print(summary)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    analyze(args.data,args.out)
