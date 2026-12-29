"""Read-only synthesis. Missing, failed and unpaired results stay distinct."""
from common import *
from run_controls import progress,write_csv
import traceback
REPORT=OUT/'report'
def curves(tr):
    """Compare non-overlapping time bins; repeated checkpoints are not independent replicates."""
    from collections import defaultdict
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    runs=tr['runs'];logs=defaultdict(list)
    for r in csvrows(DATA/'train.csv'):
        if r['variant'] in CORE:logs[9,r['variant']].append(r)
    for v in CORE:
        for s in (19,29):
            if s in runs[v]:logs[s,v]=csvrows(OUT/f'P1-{v}_s{s}'/'metrics.csv')
    ab=[('yoco','loop_norm'),('yoco_tied','loop'),('replay','yoco'),('replay','loop_norm')]
    rows=[];counts=[];line=[]
    for a,b in ab:
        for s in (9,19,29):
            if s not in runs[a] or s not in runs[b]:continue
            x,y=logs[s,a],logs[s,b]
            assert [int(z['step']) for z in x]==[int(z['step']) for z in y]==list(range(1,5001))
            d=[float(t['train_ce'])-float(u['train_ce']) for t,u in zip(x,y)]
            g={int(t['step']):float(t['val_ce'])-float(u['val_ce']) for t,u in zip(x,y) if t['val_ce'] and u['val_ce']}
            assert len(g)==53
            for edge in range(500,5001,500):
                rows.append(dict(seed=s,left=a,right=b,end_step=edge,train_ce_diff=statistics.fmean(d[edge-500:edge]),
                                 monitor_ce_diff=statistics.fmean(g[k] for k in range(edge-400,edge+1,100))))
            late=[v for k,v in g.items() if k>2500]
            counts.append(dict(seed=s,left=a,right=b,monitor_neg_last25=sum(x<0 for x in late),
                               train_1_500=statistics.fmean(d[:500]),train_4501_5000=statistics.fmean(d[4500:]),
                               final_ce_diff=runs[a][s]['ce']-runs[b][s]['ce']))
            if a=='yoco':
                t=counts[-1]
                line.append(f"seed {s} 从 {t['train_1_500']:+.4f} 到 {t['train_4501_5000']:+.4f} nat，末 25 个监控点有 {t['monitor_neg_last25']} 个低于零")
    write_csv(REPORT/'paired_curves.csv',rows)
    write_csv(REPORT/'paired_late.csv',counts)
    with plt.rc_context({'font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':'#abbac0','xtick.color':'#425767','ytick.color':'#425767'}):
        fig,axes=plt.subplots(2,4,figsize=(8.4,4.7),sharex=True,sharey='row')
        fig.subplots_adjust(left=.092,right=.984,bottom=.2,top=.79,wspace=.13,hspace=.2)
        for j,(a,b) in enumerate(ab):
            for i,field in enumerate(('train_ce_diff','monitor_ce_diff')):
                ax=axes[i,j]
                ax.axhline(0,color='#485763',lw=1,ls='--')
                ax.grid(axis='y',color='#DEE6EC',lw=.5)
                if i==0:ax.set_title(a+' − '+b,fontsize=8.6,weight='bold',color='#203B50')
                if not j:ax.set_ylabel(('Training' if not i else 'Monitor')+' ΔCE (nat)')
                for s,color,shape in [(9,'#076A9C','o'),(19,'#B64D16','s'),(29,'#007857','^')]:
                    pts=[r for r in rows if (r['seed'],r['left'],r['right'])==(s,a,b)]
                    if pts:ax.plot([r['end_step']/1000 for r in pts],[r[field] for r in pts],lw=1.35,c=color,marker=shape,ms=3,label=f'Seed {s}')
                ax.set_xticks([1,2,3,4,5])
                if i:ax.set_xlabel('Step (thousands)')
        fig.text(.025,.93,'KV comparisons over training',fontsize=12,weight='bold',color='#1B364C')
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.995,.989),frameon=False,ncol=3)
        fig.text(.025,.035,'Left minus right, in non-overlapping 500-step bins. Monitor points average five scheduled evaluations per bin.\nNegative values favor the left model. The 192-block final evaluation is held out from both panels.',fontsize=7.5,color='#435968')
        for ext in ('pdf','png'):fig.savefig(REPORT/('paired_curves.'+ext),dpi=320)
        plt.close(fig)
    return counts,('### 各种子的差异何时出现\n\n以 yoco 减 loop_norm 为例，比较前 500 步和最后 500 步的平均训练 CE 差。'
                   +'。'.join(line)+'。监控集固定为前 64 块。相邻检查点来自同一训练过程，不能作为独立重复。'
                   '曲线按 500 步不重叠分段。每段监控差只取 5 次整百步评测的平均，原始早期加密记录另保留。'
                   '这些是事后描述，终评仍只看固定的 192 块。')
def dynamics():
    """Archive missing intermediate checkpoints as missing, and keep story counts explicit."""
    path=OUT/'P0-3/gradients.csv'
    if not path.exists():return ''
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    names=('loop','yoco','replay')
    rows=[]
    for size,source in ((8,DATA/'gradients.csv'),(64,path)):
        for r in csvrows(source):
            layer=int(r['layer'])
            if r['variant'] not in names or not layer:continue
            rows.append(dict(variant=r['variant'],layer=layer,physical='ABCD'[layer-1],group=r['group'],
                             step=int(r.get('step',5000)),stories=size,cosine=float(r['cosine']),
                             norm_ratio=float(r['norm_first'])/float(r['norm_second'])))
    lookup={(r['variant'],r['group'],r['layer'],r['stories'],r['step']):r for r in rows}
    assert len(rows)==len(lookup)==216
    write_csv(REPORT/'gradient_evolution.csv',rows)
    cols=['#006B88','#B34919','#684DA3','#007958']
    with plt.rc_context({'font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':'#9DABB2','xtick.color':'#435968','ytick.color':'#435968'}):
        fig,ax=plt.subplots(2,3,figsize=(7.55,4.38),sharex=True,sharey='row')
        fig.subplots_adjust(left=.085,right=.982,bottom=.17,top=.8,wspace=.13,hspace=.22)
        steps=[50,250,1000,2500,5000]
        for col,m in enumerate(names):
            for j,metric in enumerate(('cosine','norm_ratio')):
                a=ax[j,col]
                a.axhline(j,color='#687C87',lw=.8,ls='--',zorder=1)
                a.grid(axis='y',color='#DAE3E6',linewidth=.4)
                for l,color in enumerate(cols,1):
                    y=[lookup[m,'o',l,8,s][metric] for s in steps]
                    a.plot(range(5),y,label='ABCD'[l-1],c=color,marker='os^D'[l-1],ms=3.2,lw=1.2)
                    a.scatter([5],[lookup[m,'o',l,64,5000][metric]],ec=color,marker='os^D'[l-1],fc='white',lw=1.1,s=19,zorder=4)
                a.set_xticks(range(6),['50','250','1k','2.5k','5k','5k*'],fontsize=7)
                a.axvspan(4.6,5.4,facecolor='#EFF4F5',zorder=0)
                a.set_xlim(-.19,5.4)
                if j==0:a.set_title(m,pad=6,fontsize=10,color='#192F40',weight='bold')
                if col==0:a.set_ylabel(r'Cosine $\rho_O$' if j==0 else r'$\|g_1\|_2\,/\,\|g_2\|_2$')
        fig.text(.03,.941,'Output projection gradients by physical layer',fontsize=12,weight='bold',color='#192F40')
        fig.legend(*ax[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(1.0,1.006),
                   frameon=False,ncol=4,handlelength=1.5,columnspacing=1.)
        fig.text(.03,.042,'Checkpoints shown at equal spacing. Filled markers: fixed 8 stories. Open markers (5k*): 64 stories at the same final weights.',fontsize=7.3,color='#435968')
        for ext in ('pdf','png'):fig.savefig(REPORT/('gradient_evolution.'+ext),dpi=320)
        plt.close(fig)
    def vec(n):return '、'.join(format(lookup['yoco','o',l,n,5000]['cosine'],'+.4f') for l in (1,2,3,4))
    return ('### 时间演化与扩样复核\n\n'
            f"固定 8 篇故事在第 5,000 步的 yoco 输出投影 A 至 D 梯度余弦为 {vec(8)}。"
            f"扩至 64 篇后为 {vec(64)}。A 至 C 的方向接近正交，D 的正向对齐较明显。"
            "扩样包括原 8 篇，不能视为独立复验。其余四个时点只有原 8 篇的记录，未用终步模型代替历史权重。"
            "三种模型、四个物理层和 Q、O、FFN 的 216 行分组结果见 report/gradient_evolution.csv。")
def controls():
    rows=[]
    notes=[]
    for seed in (19,29):
        for model in CORE:
            p=OUT/f'P1-{model}_s{seed}'
            if not (p/'metrics.csv').exists():continue
            logs={int(r['step']):r for r in csvrows(p/'metrics.csv')}
            for step in (1129,2001):
                a=read(p/f'control_{step}.json')
                if not a or step not in logs:
                    if step in logs:notes.append(f'{model} seed={seed} 第 {step} 步缺少替换诊断，未计入。')
                    continue
                vals=a['observations']
                if a['run']!={1129:[26348,27071],2001:[1284,1835]}[step] or not all(x.get('changed_tokens') for x in vals if x['mode']!='batch'):
                    raise ValueError('Invalid replacement control')
                groups={m:[x['grad_norm'] for x in vals if x['mode']==m] for m in ['replace_sham','replace_run']}
                if any(len(g)!=2 for g in groups.values()):raise ValueError('Missing counterfactual')
                raw=float(logs[step]['grad_norm'])
                err=abs(raw-a['replay_grad'])
                if err>1e-3 or abs(float(logs[step]['train_ce'])-a['replay_ce'])>1e-4:
                    notes.append(f'{model} seed={seed} 第 {step} 步副本不一致，未计入。')
                    continue
                rows.append(dict(seed=seed,model=model,step=step,train_grad=raw,replay_grad=a['replay_grad'],replay_abs_err=err,
                                 whole_batch_control_median=a['control_median'],whole_batch_control_max=a['control_max'],
                                 run_prev=groups['replace_run'][0],run_next=groups['replace_run'][1],
                                 sham_prev=groups['replace_sham'][0],sham_next=groups['replace_sham'][1],
                                 had_clip=raw>1,run_both_below=max(groups['replace_run'])<=1,sham_both_above=min(groups['replace_sham'])>1))
    if not rows:return [],'尚无固定更新前权重的换批结果，不能把同步裁剪直接归因于单一文本特征。'
    rows.sort(key=lambda r:(r['step'],r['seed'],CORE.index(r['model'])))
    write_csv(REPORT/'controls.csv',rows)
    lines=[r'% booktabs, graphicx',r'\begin{center}\footnotesize',r'\textbf{固定更新前权重，替换输入片段后的裁剪前梯度范数}\par\smallskip',
           r'\begin{tabular}{llrrrrrr}\toprule',r'步 / seed & 模型 & 原批 & 邻批 & 重复$^-$ & 重复$^+$ & 对照$^-$ & 对照$^+$ \\\midrule']
    for r in rows:
        lines.append(f"{r['step']} / {r['seed']} & "+r['model'].replace('_',r'\_')+' & '+' & '.join(f"{r[k]:.3f}" for k in ('train_grad','whole_batch_control_median','run_prev','run_next','sham_prev','sham_next'))+r' \\')
    lines += [r'\bottomrule\end{tabular}\par\smallskip',r'\raggedright 邻批为 10 个完整邻批的中位数。上标 $-$ 和 $+$ 分别表示从前一批、后一批取相同位置的片段，替换重复段或等长对照片段。阈值为 1。',r'\end{center}']
    atomic(REPORT/'controls.tex','\n'.join(lines)+'\n')
    notes.append('### 在更新前的同一组权重上更换文本\n\n新增训练在这两步更新前复制模型，在副本上使用前后各距 1、5、10、25、50 步的批次。另用相邻两批相同位置的文本分别替换重复段，或替换起点平移 8,192 后的等长普通段。替换后重新右移生成目标，接缝处的目标也可能变化。诊断不更新优化器，正式训练仍读取原批次。')
    for s in (1129,2001):
        r=[x for x in rows if x['step']==s]
        if not r:continue
        n=len(r);med=lambda k:statistics.median(t[k] for t in r)
        v=lambda k:statistics.median((t[k+'_prev']+t[k+'_next'])/2 for t in r)
        notes.append(f"第 {s} 步有 {n} 个模型与种子的组合，原批中 {sum(t['had_clip'] for t in r)} 个超阈。梯度范数中位数从原批 {med('train_grad'):.3f} 变为替换重复段后的 {v('run'):.3f}，等长对照为 {v('sham'):.3f}（先在两种来源间取平均）。其中 {sum(t['had_clip'] and t['run_both_below'] and t['sham_both_above'] for t in r)}/{n} 个组合同时满足原批超阈、两次替换重复段都回到阈值内、两次普通替换都仍超阈。")
    notes.append(f"副本重算原批与正式日志的梯度范数最大绝对差为 {max(r['replay_abs_err'] for r in rows):.3g}。逐项数字见 report/controls.csv。这里使用已抵达相应步骤的复训模型。它们共享数据，不能视为独立文本样本。对照片段匹配长度和序列内位置，但两处普通段各含 4 个故事结束符，重复段均无结束符。替换改变文本和局部预测目标，不能单独识别重复长度的作用，也无法重建种子 9 在两步之前的历史状态。")
    return rows,'\n\n'.join(notes)
def stability():
    info=read(OUT/'P0-1/summary.json')
    repeat=read(OUT/'P0-1/repetition.json')
    if not info:return {},'## P0-1　缺少原始日志审计'
    parts=['## P0-1　同步裁剪与输入内容',
           f"十个模型在 5,000 步中累计裁剪 {info['total_clips']} 次，其中 {info['early_clips']} 次出现在前 250 步。250 步以后，十组同时超阈的步数为 {', '.join(map(str,info['sync_after_250']))}。最后一次裁剪在第 {info['last_clipped_step']} 步。"]
    for s in ('1129','2001'):
        r=info['events'][s];g=r['grad_range'];a=info['batch_features'][s]['contrasts']['duplicate_4gram_frac']
        parts.append(f"**第 {s} 步**　十组裁剪前全局范数为 {g[0]:.3f}–{g[1]:.3f}。对每组先减去前后各 50 步的训练 CE 中位数，十组差值中位数为 {r['median_ce_delta']:+.4f} nat，有 {r['n_ce_above_median']}/10 组高于邻近水平。批内四元组重复率为 {a['value']:.2%}，附近 100 批中位数为 {a['control_median']:.2%}。")
    if repeat:
        a,b=repeat['events']
        parts.append(f"逐批扫描周期为 1 或 2 的最长连续 token 串，5,000 批中位数为 {repeat['median']:.0f}。第 1129 步的第 52–53 条序列含 {a['longest']} 个交替的 and、nothing 词元，长度排名第 {a['rank_all']}。第 2001 步的第 3–4 条序列含 {b['longest']} 个连续的 rr 词元（ID 21478），排名第 {b['rank_all']}。对应 100 个邻批的最长记录只有 {a['control_max']} 和 {b['control_max']}。连续段可跨 512 长度的输入边界，模型不会跨边界做注意力。该模式是在查看样本后选取的，未预先注册。第三长的第 2610 步含 333 个连续相同词元，没有触发裁剪。")
    parts.append("公开数据省略了原始输入片段，单步损失、梯度及对照见 P0-1/event_loss_grad.csv。异常步前后均未出现十组同步连续超阈。证据支持先排查共同数据源，尚不足以排除其他架构或优化因素。")
    rows,text=controls();parts.append(text)
    return dict(logs=info,repetition=repeat,counterfactual=rows),'\n\n'.join(parts)
def build():
    REPORT.mkdir(exist_ok=True,parents=True)
    warnings=[]
    def call(fn,default):
        try:return fn()
        except Exception as e:
            warnings.append(str(e));traceback.print_exc()
            return default
    progress(2,'核对原始批次与训练副本')
    stab,stext=call(stability,({},'P0-1 统计异常，请核对原始 CSV。'))
    progress(18,'生成机制图表')
    def probes():
        import report_probes
        return report_probes.build(ROOT)
    prob=call(probes,dict(markdown='机制图表未全部生成，请查看日志。'))
    prob['markdown']+='\n\n'+call(dynamics,'')
    geometry=read(OUT/'P0-2/geometry.json')
    if geometry:
        import numpy as np,random
        by_layer={i:{r['story']:r for r in csvrows(OUT/'P0-2/geometry.csv') if int(r['layer'])==i} for i in (5,8)}
        ids=sorted(by_layer[5]);assert len(ids)==256 and ids==sorted(by_layer[8])
        rng=random.Random(966)
        boot=np.array([rng.choices(range(256),k=256) for _ in range(5000)])
        def ratio(key):
            x=np.array([float(by_layer[8][s][key])/float(by_layer[5][s][key]) for s in ids])
            lo,hi=np.exp(np.quantile(np.log(x)[boot].mean(1),[.025,.975]))
            return dict(lo=float(lo),hi=float(hi),n_larger=int(sum(x>1)))
        geometry['story_bootstrap']={k:ratio(k) for k in ('before_wo','directional_gain','after_wo','relative')}
        ci=geometry['story_bootstrap']['relative']
        d=geometry['ratio']
        gtext=(f"### 为什么 L5 分到的注意力更多，遮挡后变化却更小\n\n"
               "对单个头的单次查询，设 p 是前 96 个键的权重和，μ远、μ近是两段各自重新归一化后的 Value 均值。"
               "遮挡前后输出的差恰为 p(μ远−μ近)。即使 p 很大，两段读出的向量接近也能使直接影响很小。"
               "本次逐项核对了这个等式。把差向量按头拼接为 D，令方向增益为 ‖DW_O‖F/‖D‖F。\n\n"
               f"对同一批 256 篇故事取几何均值，L8 与 L5 的投影前差向量范数比为 {d['before_wo']:.3f}，"
               f"方向增益比为 {d['directional_gain']:.3f}，输入残差范数比为 {d['residual']:.3f}。"
               f"相对残差的投影变化比正好为 {d['before_wo']:.3f} × {d['directional_gain']:.3f} / {d['residual']:.3f} ≈ {d['relative']:.3f}。"
               f"该比值的故事级配对 95% 区间为 [{ci['lo']:.3f}, {ci['hi']:.3f}]。"
               f"按每个查询的可见键等权分配，前 96 位的平均份额是 {np.mean(96/np.arange(128,160)):.2%}。因此 L5 的 54.28% 仅相对 L8 较高，不能据此认为它超额偏好前缀。"
               "实际读出的向量差异及其在各自输出投影上的增益都参与了差距。这里的增益取决于方向和矩阵，不能把它解释为独立改变 W_O 的因果效应。"
               "几何均值只用于乘法分解，其他表中的相对变化用算术均值。此式分解的是直接残差变化，不能直接分解 CE。")
        prob['markdown']=prob['markdown'].replace('### P0-3',gtext+'\n\n### P0-3',1) if '### P0-3' in prob['markdown'] else prob['markdown']+'\n\n'+gtext
        lines=[r'\begin{center}\small',r'\textbf{前缀遮挡的投影前后分解}\par\smallskip',r'\begin{tabular}{lrrrrr}\toprule',
               r'调用 & $\|D\|_F$ & 方向增益 & $\|DW_O\|_F$ & $\|h_{\rm in}\|_F$ & 相对变化 \\\midrule']
        for k,label in [('5','L5'),('8','L8'),('ratio','L8 / L5')]:
            lines.append(label+' & '+' & '.join(f"{geometry[k][m]:.4f}" for m in ('before_wo','directional_gain','after_wo','residual','relative'))+r' \\')
        lines+=[r'\bottomrule\end{tabular}\par\smallskip',r'\raggedright 对 256 篇故事取几何均值。每头的直接输出差为 $p(\mu_{\rm far}-\mu_{\rm near})$，其中 $p$ 是前缀注意力质量，两段分别重新归一化。$D$ 为各头差向量拼接的矩阵，方向增益为 $\|DW_O\|_F/\|D\|_F$。相对变化为 $\|DW_O\|_F/\|h_{\rm in}\|_F$。',r'\end{center}']
        atomic(REPORT/'probe_geometry.tex','\n'.join(lines)+'\n')
    progress(53,'复核同种子配对及测速')
    def train():
        import report_train
        return report_train.build(ROOT)
    tr=call(train,dict(markdown='复训表格未全部生成，请查看日志。'))
    timeline,discussion=call(lambda:curves(tr),([],'')) if tr.get('runs') else ([], '')
    tr['markdown']=tr['markdown'].replace('## P2　',discussion+'\n\n## P2　',1)
    warnings.extend(tr.get('warnings',[]))
    execution=read(OUT/'task_status.json',[])
    omitted=[r['id']+' '+r.get('reason',r['status']) for r in execution if r['phase']!='P3' and r['status']!='done']
    if not execution:omitted.append('未提供调度终态，按现存结果生成阶段性汇总。')
    meta={p.name:read(p/'summary.json') for p in OUT.iterdir() if p.is_dir() and (p/'summary.json').is_file()}
    complete=sum(s in tr.get('runs',{}).get(m,{}) for m in CORE for s in (19,29))
    header=f"""# 循环 Transformer 与 KV 复用 · 补充实验

生成于 {stamp()}。P1 共有 {complete}/10 组完成 5,000 步与终评。条件窗口复验{'已完成' if tr.get('window') else '没有完整配对结果'}。{'未完成或未触发的项目见末节。' if omitted else '计划内项目均有记录。'}

## 阅读顺序

先看同归一化条件的比较。yoco_tied 与 loop 都共用归一化，yoco、replay 与 loop_norm 都分轮归一化。yoco 与 replay 只改变第二轮读取的 KV 来源。std4 控制物理层数，std8 控制总调用深度。原有训练结果来自 RTX 3090，新增训练与交替计时使用单张云端 GPU。

终评的 192 块与故事探针回答不同问题。后者的区间不等于终评 PPL 区间，也不包含初始化的不确定性。注意力分配、加权 Value 范数和遮挡后的损失变化分别描述权重、向量大小与直接访问受限的影响。
"""
    tail="""## 使用、复核与署名

- 任务一的六篇文献横向对照初稿见归档根目录 literature.md 和 literature.tex。请小组核对原文、补充自己的比较与讨论，再合入正式报告。真实成员姓名、贡献分工及工具使用说明须由小组确认。
- 任务二图表见 report/ 及 P0-1/。LaTeX 片段需要中文支持、amsmath、booktabs 和 graphicx。原报告保留不动，原测速与本次测速条件不同。
- 公开数据见 ../kv_reuse_5000/。本目录提供报告、实验源码和汇总数据。复跑需另行准备语料和权重。
- 空白列不计入均值，未完成训练不参与终评。"""
    if omitted or warnings:tail+='\n\n### 未完成、未触发或需复核的记录\n\n'+'\n'.join('- '+s for s in omitted+warnings)
    md='\n\n'.join([header,stext,'## P0-2 与 P0-3　共享 KV 的读取与反向传播',prob['markdown'],tr['markdown'],tail])
    atomic(OUT/'README_SUPPLEMENT.md',md+'\n')
    summary=dict(generated_at=stamp(),reference_seed9={k:{h:float(r[h]) for h in ('final_ce','final_ppl','seconds')} for k,r in BASE.items()},
                 completed_p1=complete,omissions=omitted,warnings=warnings,stability=stab,geometry=geometry,measurements={k:v for k,v in meta.items() if k!='P0-1'},
                 seed_stats=tr.get('seed_stats'),paired=tr.get('paired'),timeline=timeline,window_decision=read(OUT/'window_decision.json'),
                 files=sorted(p.relative_to(OUT).as_posix() for p in REPORT.glob('*') if p.is_file()))
    atomic(OUT/'final_summary.json',summary)
    progress(100,f'汇总完成 · {complete}/10 组复训 · {len(warnings)} 项警告')
    if warnings:raise RuntimeError('Review reporting warnings: '+str(warnings))
if __name__=='__main__':build()
