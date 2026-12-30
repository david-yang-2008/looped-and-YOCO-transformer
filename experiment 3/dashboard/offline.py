"""Export the actual training dashboard as one self-contained HTML, only after verification."""
from pathlib import Path
import sys, io, json,csv,math,statistics,zipfile,hashlib
from html import escape
from datetime import datetime
from statistics import mean,stdev
import publish
HERE=Path(__file__).resolve().parent
RUNS=HERE.parent/'runs'
def aggregate():
    rows=[]
    arms={'R':'全局回放','W':'A、B 短窗','WS':'A、B 短窗及分轮投影','D':'A、B 短窗，C、D 分轮投影','C':'C、D 短窗','S':'全局窗口，A、B 分轮投影'}
    for arm,name in arms.items():
        d=[json.loads((RUNS/f'{arm}_s{k}/done.json').read_text(encoding='utf8')) for k in (9,19,29)]
        assert all(v['success'] and v['steps']==5000 and v['arm']==arm and v['seed']==s for v,s in zip(d,(9,19,29)))
        def avg(k):return mean(x[k] for x in d)
        def sd(k):return stdev(x[k] for x in d)
        rows.append(dict(arm=arm,design=name,params=d[0]['params'],kv_mib_bf16=d[0]['kv_mib_bf16'],mean_ce=avg('final_ce'),sd_ce=sd('final_ce'),mean_ppl=avg('final_ppl'),sd_ppl=sd('final_ppl'),mean_median_tps=avg('median_tok_s'),mean_minutes=avg('seconds')/60,mean_peak_mib=avg('peak_mib')))
    return rows

def export():
    state=json.loads((HERE.parent/'verification/lease.json').read_text(encoding='utf8'))
    proof=json.loads((HERE.parent/'verification'/'summary.json').read_text(encoding='utf8'))
    assert all(proof[k]==18 for k in ('completed','verified','loaded_weights')) and proof['archive_checked']
    assert state['lease'].get('finished') and not state['connected']
    raw=publish.publish()
    assert raw['status']['phase']=='plan_complete' and all(r['weights'] for r in raw['runs']) and len(raw['runs'])==18
    dest=HERE/'delivery'
    dest.mkdir(exist_ok=True)
    rows=aggregate()
    with (dest/'by_arm.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    data=''
    for x in rows:
        data+=f"""<tr><th>{x['arm']}</th><td>{x['design']}</td><td>{x['mean_ce']:.5f} ± {x['sd_ce']:.5f}</td><td>{x['mean_ppl']:.4f} ± {x['sd_ppl']:.4f}</td><td>{x['kv_mib_bf16']:.2f}</td><td>{x['params']:,}</td><td>{x['mean_median_tps']:,.0f}</td><td>{x['mean_minutes']:.1f}</td></tr>"""
    box=f"""<section class="box tableBox"><div class="spread tableTop"><div><h2>六组终评对照</h2><p class="small">各组三个种子等权。CE、PPL 列出均值 ± 样本标准差，越低越好。吞吐量取各次中位数的平均值。</p></div></div>
    <div class="scroll"><table><thead><tr><th>方案</th><th>改动</th><th>终评 CE</th><th>终评 PPL</th><th>KV MiB</th><th>参数量</th><th>token/s</th><th>分钟 / 次</th></tr></thead><tbody>{data}</tbody></table></div>
    <p class="small tableNote">W 与 C 只交换短窗位置。WS 与 D 只交换分轮投影位置。WS 与 R 同时改变窗口和参数共享。KV 按单序列 512 词元、BF16 计算，与训练峰值显存分开报告。</p></section>"""
    source=(HERE/'index.html').read_text(encoding='utf8')
    source=source.replace('<section class="box tableBox">',box+'\n <section class="box tableBox">',1)
    i=source.index('function reload(){');j=source.index("if('ResizeObserver' in window)",i)
    init="""$('refresh').hidden=true;$('follow').hidden=true;
snap="""+json.dumps(raw,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')+""";
refresh();
focus=key('WS',9);
chosen=['R','W','WS','D','C','S'].map(arm=>key(arm,9));follow=false;overlay=true;
metric=2;
for(const btn of $('tabs').querySelectorAll('button'))btn.setAttribute('aria-pressed',String(Number(btn.dataset.m)===metric));
overview();draw();
"""
    source=source[:i]+init+source[j:]
    i=source.index('function tick(){');j=source.index('function ',i+17)
    source=source[:i]+"""function tick(){
 txt('syncLabel','离线归档');$('syncLabel').className='live';
 txt('synced','终步权重全部通过复核');
 txt('phase','已完成');txt('notice',snap.note);$('notice').hidden=!snap.note;
 txt('leaseTitle','实际租用时长');txt('clock',duration(lease.finished-lease.start));
 txt('deadlines','结束时间 '+prettyTime(lease.finished,true));bar('timeBar',1,false);
}
"""+source[j:]
    source=source.replace('每 10 秒读取同目录 data.js，时间均为本机当地时间。页面只读，无法停止训练或计费。','此文件已内嵌全部图表数据，离线可用。逐步日志另见结果包。').replace('预计全期费用','租用费用').replace('预计预算余量','预算余量').replace('循环 Transformer 训练看板','循环 Transformer 实验结果').replace('任务三 · 训练看板','任务三 · 终评与训练曲线')
    assert 'function matrix()' in source and 'function plot()' in source and 'function draw()' in source and 'function reload()' not in source
    (dest/'实验三结果.html').write_text(source,encoding='utf8')
    print(dest)
if __name__=='__main__':export()

