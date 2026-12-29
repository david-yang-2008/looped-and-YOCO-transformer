"""Build artifacts/补充报告.tex from the unpacked, validated supplement.

Run after report.py. Requires Python 3.9+ and no third-party Python modules.
For a PDF, run XeLaTeX twice in the artifacts directory. The template uses
the original report's Windows fonts. The generator never changes source data.
"""
import argparse
import csv
import json
import math
import random
import statistics as stats
from pathlib import Path

SEEDS = (9, 19, 29)
CORE = ('loop', 'loop_norm', 'yoco_tied', 'yoco', 'replay')
LEGEND = ('std8', 'loop', 'loop_norm', 'yoco', 'replay')
CONTRASTS = ('yoco_tied - loop', 'yoco - loop_norm', 'replay - loop_norm',
             'replay - yoco', 'loop_norm - loop', 'yoco - yoco_tied')

HEADER = r"""% !TeX program = xelatex
% Compile twice from artifacts/. Companion files are in report/, P0-1/ and ../.
\RequirePackage{fix-cm}
\documentclass[11pt,a4paper]{article}
\usepackage[left=21mm,right=21mm,top=23mm,bottom=22mm,headheight=23pt,headsep=6mm,footskip=11mm]{geometry}
\usepackage{fontspec,xeCJK}
\setmainfont{Times New Roman}
\setmonofont{Consolas}
\setCJKmainfont{SimSun}[AutoFakeBold=2]
\setCJKsansfont{Microsoft YaHei}
\setCJKmonofont{Microsoft YaHei}
\usepackage{amsmath,amssymb,booktabs,array,graphicx,xcolor,fancyhdr,hyperref}
\definecolor{navy}{HTML}{153550}
\definecolor{jade}{HTML}{006F67}
\definecolor{muted}{HTML}{445F72}
\definecolor{pale}{HTML}{EAF4F3}
\definecolor{rulegrey}{HTML}{BDC9D0}
\definecolor{ink}{HTML}{1A3348}
\hypersetup{colorlinks=true,urlcolor=jade,linkcolor=navy,pdftitle={循环 Transformer 与 KV 复用：补充实验},pdfsubject={深度学习中的最优化方法 第九题}}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\sffamily\small\color{navy}深度学习中的最优化方法\quad\textcolor{jade}{/}\quad 第九题}
\fancyhead[R]{\sffamily\small\color{muted}循环 Transformer 与 KV 复用\quad\textcolor{jade}{/}\quad 补充实验}
\fancyfoot[L]{\sffamily\small\color{muted}TinyStories\quad $\cdot$\quad 5\,000 步\quad $\cdot$\quad \sectiontag}
\fancyfoot[R]{\sffamily\small\color{navy}\thepage\quad\textcolor{rulegrey}{/}\quad \pageref*{lastpage}}
\renewcommand{\headrule}{\hbox to\headwidth{\color{rulegrey}\leaders\hrule height .55pt\hfill}}
\newcommand{\sectiontag}{}
\newcommand{\pageof}[3]{\ifnum#1>1\relax\clearpage\fi
\renewcommand{\sectiontag}{#2}\pdfbookmark[1]{#3}{page#1}
{\sffamily\small\bfseries\color{jade}0#1\quad\rule[.35ex]{8mm}{.8pt}\quad #2\par}
{\sffamily\fontsize{19}{25}\selectfont\bfseries\color{navy}#3\par}\vspace{2pt}}
\newcommand{\emphline}[1]{{\sffamily\bfseries\color{navy}#1}}
\newcommand{\sub}[1]{\par\vspace{3pt}{\sffamily\bfseries\color{navy}\fontsize{12}{16}\selectfont #1\par}}
\newcommand{\note}[1]{\par{\fontsize{9.1}{12.7}\selectfont\color{muted}#1\par}}
\newcommand{\takeaway}[1]{\par\begingroup\setlength{\fboxsep}{7pt}
\colorbox{pale}{\parbox{\dimexpr\linewidth-14pt\relax}{\color{navy}#1}}\par\endgroup}
\newcommand{\plot}[2]{\par{\centering\includegraphics[width=#1\linewidth]{#2}\par}}
\setlength{\parindent}{0pt}\setlength{\parskip}{4.5pt}
\setlength{\emergencystretch}{1.5em}
\raggedbottom
\begin{document}
\color{ink}\fontsize{10.6}{15.7}\selectfont
\setlength{\abovedisplayskip}{5pt}\setlength{\belowdisplayskip}{5pt}
"""


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def number(value, fmt='.4f'):
    if value is None or value == '':
        return '--'
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f'Nonfinite value {x}')
    return '$' + format(x, fmt) + '$'


def pct(value, n=2, sign=False):
    return '$' + format(100 * float(value), ('+' if sign else '') + f'.{n}f') + r'\%$'


def ci(lo, hi, digits=5):
    return '$[' + format(float(lo), f'+.{digits}f') + r',\, ' + format(float(hi), f'+.{digits}f') + ']$'


def code(value):
    return r'\texttt{' + value.replace('_', r'\_') + '}'


def label(a):
    return r' $-$ '.join(code(k) for k in a.split(' - '))


def table(header, entries, split=(), fontsize=9.8, leading=12.4):
    lines = [r'\par\begingroup\setlength{\tabcolsep}{2pt}\renewcommand{\arraystretch}{1.09}',
             rf'\fontsize{{{fontsize}}}{{{leading}}}\selectfont\centering',
             r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l' + 'r' * (len(header)-1) + r'@{}}\toprule',
             ' & '.join(header) + r' \\\midrule']
    for i, cells in enumerate(entries):
        if len(cells) != len(header):
            raise ValueError('Column count mismatch')
        if i in split:
            lines.append(r'\midrule')
        lines.append(' & '.join(map(str, cells)) + r' \\')
    lines.append(r'\bottomrule\end{tabular*}\par\endgroup')
    return '\n'.join(lines)


def baseline_window(data, baseline):
    """Reproduce the original report's exact story ordering and percentile convention."""
    x, y = 'local_last', 'local_first'
    m = {x: {}, y: {}}
    for row in rows(data / 'interventions.csv'):
        if row['variant'] in m and row['step'] == '5000':
            m[row['variant']][row['story']] = float(row['ce128'])
    if len(m[x]) != 256 or m[x].keys() != m[y].keys():
        raise ValueError('Unpaired seed 9 story records')
    d = [m[x][k] - m[y][k] for k in sorted(m[x])]
    rng = random.Random(966)
    sample = sorted(stats.fmean(rng.choices(d, k=256)) for _ in range(5000))
    def quantile(p):
        n = (len(sample)-1)*p
        i = int(n)
        return sample[i] + (n-i)*(sample[i+1]-sample[i])
    return dict(seed=9, final_ce_delta=float(baseline[x]['final_ce'])-float(baseline[y]['final_ce']),
                block_n_negative=None, story_mean=stats.fmean(d),
                story_ci95=[quantile(.025), quantile(.975)])


class Document:
    def __init__(self, root):
        self.root = root.resolve()
        self.art = self.root / 'artifacts'
        self.out = self.art / 'report'
        self.data = self.root / 'DLOPT9' / 'data'
        self.base = {r['variant']: r for r in rows(self.data / 'experiments.csv')}
        self.summary = read(self.art / 'final_summary.json')
        self.pairs = {r['contrast']: r for r in rows(self.out / 'train_paired.csv') if r['metric'] == 'ce'}
        self.scores = {(r['model'], int(r['seed'])): r for r in rows(self.out / 'train_results.csv')
                       if r['status'] == 'available' and r['model'] in CORE}
        self.full = [s for s in SEEDS if all((m, s) in self.scores for m in CORE)]
        self.att = {(r['variant'], int(r['layer'])): r for r in rows(self.art / 'P0-2/attention.csv')}
        self.delta = {(r['variant'], r['metric']): r for r in rows(self.art / 'P0-2/attention_paired.csv')
                      if r['contrast'] == 'L8-L5'}
        self.config = read(self.art / 'P0-4/config.json')
        self.crosscheck()

    def crosscheck(self):
        """Fail on incomplete summaries or mixed snapshots rather than silently reusing figures."""
        if self.summary.get('warnings'):
            raise ValueError('Regenerate and verify report.py before compiling: ' + str(self.summary['warnings']))
        if not {9, 19}.issubset(self.full):
            raise ValueError('This report requires complete seed 9 and 19 controls')
        if self.summary['completed_p1'] != len(self.scores) - len(CORE):
            raise ValueError('Inconsistent P1 totals')
        for p in ('P0-2', 'P0-3'):
            rec = read(self.art / p / 'summary.json')
            if (rec['seed'], rec['step'], rec['n_stories']) != (9, 5000, 256):
                raise ValueError('Unexpected probe scope')
            if any(self.config['weights'][model] != digest for model, digest in rec['checkpoint_sha256'].items()):
                raise ValueError('Checkpoint mismatch')
        for s in SEEDS[1:]:
            for m in CORE:
                path = self.art / f'P1-{m}_s{s}' / 'summary.json'
                if not path.exists():
                    if (m, s) in self.scores:
                        raise ValueError(f'Missing run {m}/{s}')
                    continue
                r = read(path)
                if r.get('success') and ((m, s) not in self.scores or
                        abs(float(self.scores[m, s]['ce']) - r['final_ce']) > 1e-9):
                    raise ValueError('New run arrived after report.py. Refresh paired tables and plots.')
        for stem in ('train_seeds', 'paired_curves', 'bench_overview', 'probe_attention',
                     'probe_values', 'probe_states', 'gradient_evolution'):
            if not (self.out / (stem+'.pdf')).is_file():
                raise FileNotFoundError(stem)
        for path in (self.root / 'literature.tex', self.art / 'P0-1/gradient_norm.pdf'):
            if not path.is_file():
                raise FileNotFoundError(path)

    def intro(self):
        ppl = {(r['model']): r for r in rows(self.out / 'train_summary.csv') if r['metric'] == 'ppl'}
        data = []
        for model in CORE:
            rec = ppl[model]
            data.append([code(model), *(number(self.scores.get((model, s), {}).get('ppl')) for s in SEEDS),
                         number(rec['mean']), number(rec['sd']), number(self.base[model]['kv_mib_fp32'], '.0f')])
        t1 = table(['模型', '种子 9', '种子 19', '种子 29', '均值', '样本 SD', 'KV（MiB）'], data)
        data = []
        for k in CONTRASTS:
            r = self.pairs[k]
            data.append([label(k), *(number(r[f'seed_{s}'], '+.5f') for s in SEEDS),
                         number(r['mean'], '+.5f'), number(r['sd'], '.5f'), f"{r['n_negative']}/{r['n']}"])
        t2 = table(['左模型减右模型', '种子 9', '种子 19', '种子 29', '均差', '样本 SD', '负差'], data, (2, 4))
        a, b, c, d = [self.pairs[k] for k in CONTRASTS[:4]]
        flip = all(int(r['n_negative']) > 0 and int(r['n_positive']) > 0 for r in (a, b))
        change = ('两种归一化条件下，统一读取首轮末层 KV 的效果都随种子反转。'
                  if flip else '统一读取首轮末层 KV 的效果见下方的同种子配对差。')
        full = '、'.join(map(str, self.full))
        blank = '横线为未取得的结果。' if self.summary['completed_p1'] < 10 else ''
        return rf"""
\pageof{{1}}{{受控消融与跨种子复验}}{{缓存减半后，哪种读取方式更可靠？}}
\takeaway{{\emphline{{主要发现}}\quad {change}逐层回放相对分轮重算在 {c['n_negative']}/{c['n']} 个种子上降低终评 CE，相对统一读取在 {d['n_negative']}/{d['n']} 个种子上更低。}}
四个物理层按 A、B、C、D 执行两轮。第二轮的 \texttt{{loop}} 每次重算 KV，\texttt{{yoco\_tied}} 全读首轮 D。各自改用分轮 RMSNorm 后得到 \texttt{{loop\_norm}} 和 \texttt{{yoco}}。\texttt{{replay}} 也分轮归一化，但逐层读取首轮 A、B、C、D。后两者参数和缓存相同。
\plot{{.84}}{{report/train_seeds.pdf}}
\sub{{终评困惑度与缓存}}
{t1}
\note{{新增复训完成 {self.summary['completed_p1']}/10 组。完整种子为 {full}。KV 按一条 512 token 序列、FP32 计算。{blank}}}
\sub{{同种子内的交叉熵差（nat/目标）}}
{t2}
\note{{负差有利于左侧。每行只统计两侧都完成的种子，SD 分母为 $n-1$。最多三个种子，方向一致性无法替代总体显著性检验。种子 9 使用 RTX 3090，新训练使用 RTX 4090，硬件差异也可能影响数值。}}
\emphline{{固定协议}}\quad TinyStories，TinyLlama 32k，宽度 512，8 头，前馈宽度 2\,048。BF16 混合精度，AdamW 学习率 $3\times10^{{-4}}$、权重衰减 0.01，裁剪阈值 1。每步 $4\times16\times512$ 个目标，同序训练 5\,000 步。仅用终步权重评估固定 192 块，共 98\,304 个目标。
"""

    def time_and_window(self):
        timeline = rows(self.out / 'paired_late.csv')
        a = [r for r in timeline if r['left'] == 'yoco']
        b = [r for r in timeline if r['left'] == 'replay' and r['right'] == 'yoco']
        results = []
        for subset in (a, b):
            for i, rec in enumerate(subset):
                results.append([label(rec['left'] + ' - ' + rec['right']) if i == 0 else '', rec['seed'],
                                number(rec['train_1_500'], '+.5f'), number(rec['train_4501_5000'], '+.5f'),
                                rec['monitor_neg_last25'] + '/25', number(rec['final_ce_diff'], '+.5f')])
        t1 = table(['比较', '种子', '前 500 步', '末 500 步', '后期监控负差', '终评差'], results, (len(a),))
        curve = [r for r in rows(self.out / 'paired_curves.csv')
                 if r['left']=='yoco' and r['right']=='loop_norm' and r['seed']=='19']
        def first_pos(k):
            z = next((int(r['end_step']) for r in curve if float(r[k]) > 0), None)
            return f'第 {z-499}--{z} 步' if z else '全程未转正'
        win = [baseline_window(self.data, self.base)]
        pair = self.art / 'P2-pair/summary.json'
        if pair.exists():
            rec = read(pair)
            if rec.get('success'):
                if ((rec['blocks'], rec['stories'], rec['seed']) != (192, 256, 19) or
                        rec['direction'] != 'CE(local_last) - CE(local_first)'):
                    raise ValueError('Unexpected window protocol')
                win.append(rec)
        heading = ['种子', '终评 CE 差', '终评负差块数', '故事 CE 差', r'故事配对 95\% 区间', '含零']
        cells = []
        for w in win:
            lo, hi = w['story_ci95']
            blocks = w['block_n_negative']
            cells.append([w['seed'], number(w['final_ce_delta'], '+.5f'),
                          f'{blocks}/192' if blocks is not None else '--',
                          number(w['story_mean'], '+.5f'), ci(lo,hi), '是' if lo <= 0 <= hi else '否'])
        phrase = '种子 19 尚无完整配对结果，未纳入比较。'
        if len(win) == 2:
            y = win[1]
            phase = '低于' if y['final_ce_delta'] < 0 else ('高于' if y['final_ce_delta'] > 0 else '等于')
            phrase = (f"复验中 WWWG 的终评 CE {phase} GWWW。按故事计算，"
                      f"{y['story_n_negative']}/256 篇的差值为负。")
        return rf"""
\pageof{{3}}{{训练动力学与窗口对照}}{{早期损失领先，能否延续到终评？}}
\plot{{.91}}{{report/paired_curves.pdf}}
\note{{每个点覆盖 500 步，区间不重叠。上排为训练 CE 差的区间均值，下排为固定 64 块监控集上五个整百步差值的均值。虚线为零。训练、监控与 192 块终评使用不同目标。}}
\sub{{早期到后期的同种子配对差（nat/目标）}}
{t1}
\emphline{{种子 19 的转折}}\quad \texttt{{yoco}} 减 \texttt{{loop\_norm}} 的平均训练差在{first_pos('train_ce_diff')}首次为正，监控差则在{first_pos('monitor_ce_diff')}首次为正。末 25 个整百步监控点中，种子 9 有 {a[0]['monitor_neg_last25']} 个为负，种子 19 仅 {a[1]['monitor_neg_last25']} 个为负。相邻点来自同一次训练，不能视作独立试验。
\sub{{同样只保留一次全局读取，放在何处？}}
第二轮的 W 仅看最近 64 个位置，G 可看完整历史。两模型同读首轮 D，固定按 WWWG 减 GWWW 计算差值。负值意味着把全局读取放在第 8 次调用时损失更低。
{table(heading, cells)}
{phrase}种子 9 的原始归档没有逐块终评结果，故仅列终评均差。
\note{{故事探针与终评分开抽取。每篇取末 32 个目标，按故事哈希配对。固定权重后有放回重抽 256 篇，共 5\,000 次，随机种子 966，取 2.5\% 与 97.5\% 分位数。区间只反映故事抽样波动。}}
"""

    def stability(self):
        s = self.summary['stability']
        logs, repeats = s['logs'], s['repetition']
        ev = []
        for row in repeats['events']:
            step = row['step']
            rec = logs['events'][str(step)]
            gmin, gmax = rec['grad_range']
            ev.append([step, 'and / nothing 交替' if step == 1129 else 'rr 连续', row['longest'],
                       row['control_max'], f'{gmin:.3f}--{gmax:.3f}', number(rec['median_ce_delta'], '+.4f')])
        ctrl = s['counterfactual']
        cells = []
        for st in (1129,2001):
            for sd in sorted({r['seed'] for r in ctrl if r['step'] == st}):
                part = [r for r in ctrl if (r['seed'], r['step']) == (sd, st)]
                def typical(k):
                    return number(stats.median(r[k] for r in part), '.3f')
                def repl(k):
                    return number(stats.median((r[k+'_prev']+r[k+'_next'])/2 for r in part), '.3f')
                n = len(part)
                good = sum(bool(r['had_clip'] and r['run_both_below'] and r['sham_both_above']) for r in part)
                cells.append([st, sd, typical('train_grad'), typical('whole_batch_control_median'),
                              repl('run'), repl('sham'), f'{good}/{n}'])
        sync = '、'.join(map(str,logs['sync_after_250']))
        audit_table = table(['步数','连续模式','长度','邻批最长','梯度范数范围',r'训练 $\Delta$CE'],ev)
        return rf"""
\pageof{{4}}{{训练稳定性与匹配干预}}{{两个批次为何让十组模型同时触发裁剪？}}
种子 9 的十组模型合计 50\,000 次更新中，{logs['total_clips']} 次裁剪有 {logs['early_clips']} 次发生在前 250 步。之后十组同步超阈只出现在第 {sync} 步。第 {logs['last_clipped_step']} 步后未再触发。
\plot{{.76}}{{P0-1/gradient_norm.pdf}}
\note{{五个代表模型的裁剪前全局梯度范数。浅线为逐步值，深线为 51 步居中中位数，水平虚线为阈值 1，橙点标出本次审查的两步。}}
\sub{{还原种子 9 的输入}}
{audit_table}
事后扫描 5\,000 批中周期为 1 或 2 的最长连续词元串，中位数为 {repeats['median']:.0f}。两段依次排第一、第二，均跨序列边界，注意力不会跨界。每组训练 CE 减前后各 50 步的中位数，再取十组中位数，两次符号相反。
\sub{{固定更新前权重，分别替换重复段和等长普通段}}
{table(['步数','种子','原批','完整邻批','换重复段','换普通段','符合条件'],cells)}
\note{{数值为裁剪前梯度范数的跨模型中位数。完整邻批取前后各距 1、5、10、25、50 步的中位数。替换段取前一批和后一批相同位置的文本，先在两个来源间平均。普通段起点平移 8\,192，保持长度和序列内位置相同。}}
符合条件指原批超阈，替换重复段两次均回到阈值内，换普通段两次均仍超阈。这支持两个特定片段触发梯度升高。替换同时改变内容与右移目标，且普通段各含 4 个故事终止符。不能单独归因于重复长度，也不能复原种子 9 的历史权重。
"""

    def benchmark(self):
        raw = rows(self.art / 'P0-4/benchmarks.csv')
        x = {(r['model'], int(r['batch'])): r for r in raw}
        cells = []
        for m in ('std4','std8',*CORE):
            a = x[m,64]
            cells.append([code(m), number(float(a['train_tok_s'])/1000, '.2f'),
                          number(float(a['train_tok_s_mad'])/1000, '.2f'),
                          number(a['prefill_ms'],'.2f'), number(a['decode_tok_s'],'.0f'),
                          number(a['decode_peak_mib'],'.1f'), number(a['peak_mib'],'.1f'), number(a['kv_mib'],'.0f')])
        def change(metric, a='yoco', b='loop_norm'):
            return pct(float(x[a,64][metric])/float(x[b,64][metric])-1, sign=True)
        dev = self.config['gpu']
        return rf"""
\pageof{{5}}{{单卡交替测速与峰值显存}}{{缓存减半，解码和预填充各节省多少？}}
{dev} 上轮换七种模型的顺序，每个模型在每个位置各出现一次。每轮重新加载终步权重，预热后同步计时。报告七轮中位数，误差线为中位绝对偏差（MAD）。
\plot{{.85}}{{report/bench_overview.pdf}}
\note{{推理为 FP32。每批预热 384 个位置和 8 步解码，再计时 384 个位置的预填充与 128 步逐词元推理，每步输入真实词元。吞吐按全批合计。训练为 BF16 混合精度，预热一次更新，再计时两次更新。}}
\sub{{训练吞吐与批量 64 的推理结果}}
{table(['模型','训练','MAD','预填充','解码','解码峰值','全程峰值','KV'],cells)}
\note{{训练吞吐及 MAD 用千 token/s，预填充用 ms，解码用 token/s，显存用 MiB。显存取 PyTorch 已分配量的阶段峰值，含模型和输入。训练的微批为 4，累积 16 次，与推理批量无关。}}
\emphline{{训练}}\quad \texttt{{loop\_norm}} 相对 \texttt{{loop}} 的吞吐变化为 {change('train_tok_s','loop_norm','loop')}。原报告不同卡、不同时间的速度差不能归因于多出的归一化参数。
\par\emphline{{推理}}\quad 批量 64 时，\texttt{{yoco}} 相对 \texttt{{loop\_norm}} 的解码吞吐变化为 {change('decode_tok_s')}，解码峰值变化 {change('decode_peak_mib')}，全程峰值变化 {change('peak_mib')}。预填充保留全部位置的词表投影，动态缓存拼接也占用临时显存。吞吐可受带宽和调度影响，未直接测量显存带宽。
"""

    def attention(self):
        a, b = [self.att['yoco', i] for i in (5,8)]
        q, short = [self.delta['yoco', key] for key in ('delta_ce', 'mask_first8')]
        starts = {(r['variant'],int(r['layer'])): r for r in rows(self.art / 'P0-2/story_starts.csv')}
        cells = []
        for name, r in (('L5',a), ('L8',b)):
            cells.append([name, pct(r['far']), pct(r['contrib_prefix']), number(r['delta_ce'],'+.5f'),
                          ci(r['delta_lo'],r['delta_hi']), r['delta_positive']+'/256'])
        cells.append(['L8 $-$ L5','--','--',number(q['mean'],'+.5f'),ci(q['lo'],q['hi']),q['n_positive']+'/256'])
        heads = []
        contrast = '、'.join(number(self.delta[m,'delta_ce']['mean'],'+.5f') for m in ('std8','loop','replay'))
        for name, x, y in (('末尾窗口',a,b),('真实开头窗口',starts['yoco',5],starts['yoco',8])):
            heads.append([name,*(pct(r[k]) for r in (x,y) for k in ('first1','first4','first8'))])
        return rf"""
\pageof{{6}}{{信息读取与故事级干预}}{{L5 分给前缀的权重更高，遮挡代价却更小}}
在种子 9 的 \texttt{{yoco}} 终步权重上，取原报告的 256 篇故事。每篇取末 160 个词元，前 159 个作输入，仅在最后 32 个查询处，禁止指定调用访问第 0--95 个键。其余查询不变，按真实前文评估。
\plot{{.84}}{{report/probe_attention.pdf}}
\sub{{同一份首轮 D 缓存，两种读取}}
{table(['调用','前缀权重','加权范数占比','遮挡增量','配对区间','正差篇数'], cells)}
\note{{加权范数占比为前缀 $\sum_j a_{{tj}}\|V_j\|_2$ 除以全部可见键的相应和，再跨查询、头和故事平均。$\Delta$CE 为遮挡减原始损失，单位 nat/目标。95\% 区间按第 3 页的故事重抽样方法计算，未经多重比较校正。}}
L5 的区间含零，L8 的区间及两次增量之差均高于零。均匀分配给因果可见键时，前 96 位平均占 {pct(stats.fmean(96/i for i in range(128,160)))}，高于两层的实测值。因此 L5 的权重高于 L8，尚不能说明 L5 偏好远端。
\par 同样的 L8 减 L5 遮挡增量差在 \texttt{{std8}}、\texttt{{loop}}、\texttt{{replay}} 分别为 {contrast} nat。模型内的方向一致，差距大小有所不同。
\sub{{窗口首位能否解释这一差距？}}
{table(['取样位置','L5 前 1','前 4','前 8','L8 前 1','前 4','前 8'],heads)}
单独遮掉原窗口首 8 位，L8 减 L5 的增量差为 {number(short['mean'],'+.5f')}，区间 {ci(short['lo'],short['hi'])} 含零。原窗口首位可能在句中，换成故事真实开头后，前 8 位权重在两层反向变化。窗口变更也更换上下文和目标，不能据此认定有固定的注意力汇聚位置。
"""

    def geometry(self):
        geom = self.summary['geometry']
        if geom['weights'] != self.config['weights']['yoco']:
            raise ValueError('Geometry uses a different checkpoint')
        a, b = (self.att['yoco',i] for i in (5,8))
        dat = []
        for k, name in [('5','L5'), ('8','L8'), ('ratio','L8 / L5')]:
            dat.append([name,*(number(geom[k][metric],'.4f') for metric in
                       ('before_wo', 'directional_gain', 'after_wo','residual','relative'))])
        q = geom['ratio']
        ci_ratio = geom['story_bootstrap']['relative']
        def duo(key, fmt='.3f'):
            return ' 和 '.join(number(row[key],fmt) for row in (a,b))
        title = ['调用',r'$\|D\|_F$',r'$g$',r'$\|DW_O\|_F$',r'$\|h_{\rm in}\|_F$','相对变化']
        return rf"""
\pageof{{7}}{{Value 向量与输出投影}}{{从注意力权重到残差变化，差距在哪里放大？}}
两次读取的 Value 张量完全相同。前 96 个键与后 63 个键的头内平均范数分别为 {number(a['v_prefix'],'.3f')} 和 {number(a['v_near'],'.3f')}。前缀的加权范数占比紧随注意力占比，仍未解释遮挡代价的反差。
\plot{{.80}}{{report/probe_values.pdf}}
\note{{上图按每个位置汇总 256 篇故事与 8 个头的 Value 范数，中线为中位数，阴影为第 5 至第 95 百分位。下两图比较注意力与加权范数的位置分布。横轴用对数尺度，虚线为前缀终点。}}
\sub{{遮挡改变的是两段读出向量之差}}
对一个头和一次查询，设 $p$ 是前缀总权重，$\mu_F,\mu_N$ 是前缀和近文各自归一化的 Value 均值。遮挡后近文重新归一化，原读出减遮挡读出的差恰为
\[
  p\mu_F+(1-p)\mu_N-\mu_N=p(\mu_F-\mu_N).
\]
前缀内向量和的范数与各项范数和之比，L5 和 L8 分别为 {duo('prefix_coherence')}。L5 发生更多方向抵消。将各头差向量拼成 $D$，定义方向增益 $g=\|DW_O\|_F/\|D\|_F$。
{table(title,dat,(2,))}
\note{{同一层的相对变化为 $\|DW_O\|_F/\|h_{{\rm in}}\|_F$。为保留乘法分解，表内对 256 篇故事取几何均值。}}
L8 相对 L5 的变化倍数为 $ {q['before_wo']:.3f}\times {q['directional_gain']:.3f}/{q['residual']:.3f}\approx {q['relative']:.3f}$，配对 95\% 区间 $[{ci_ratio['lo']:.3f},\,{ci_ratio['hi']:.3f}]$。投影前的差向量更大，沿该方向的投影增益也更大。
\par\emphline{{预测端}}\quad 从原预测到遮挡预测的平均 KL 散度分别为 {duo('kl','.5f')} nat。上述恒等式只分解局部变化，无法把 CE 增量拆成独立原因。L5 之后仍有三次调用，残差也保留其他信息路径。
"""

    def states(self):
        p = self.art / 'P0-3'
        act = {(r['variant'], int(r['layer'])):r for r in rows(p / 'activations.csv')}
        spec = {(r['variant'], r['matrix']):r for r in rows(p / 'ranks.csv')}
        gamma = [float(r['relative_l2']) for r in rows(p / 'norm_parameters.csv') if r['variant']=='loop_norm']
        a_rows, s_rows, ratios = [], [], []
        for m in LEGEND:
            a, b = act[m,4], act[m,8]
            a_rows.append([code(m),number(a['rms'],'.3f'),number(b['rms'],'.3f'),
                           number(float(b['rms'])/float(a['rms']),'.3f'),number(a['max_abs'],'.2f'),
                           number(b['max_abs'],'.2f'), number(1e6*float(a['outlier_frac']),'.1f'),
                           number(1e6*float(b['outlier_frac']),'.1f')])
            ratios.append(float(spec[m,'H8']['effective_rank'])/float(spec[m,'H4']['effective_rank']))
            s_rows.append([code(m),*(number(spec[m,t][name],'.1f') for t in ('H4','H8','K_D','V_D')
                                    for name in ('effective_rank','centered_rank'))])
        c, d = [self.pairs[k] for k in CONTRASTS[-2:]]
        return rf"""
\pageof{{8}}{{激活与矩阵奇异值谱}}{{第二轮激活更大，表示是否收缩到少数方向？}}
\plot{{.77}}{{report/probe_states.pdf}}
\sub{{残差流的尺度变化}}
{table(['模型','RMS$_4$','RMS$_8$','比值','极值$_4$','极值$_8$','异常$_4$','异常$_8$'],a_rows)}
\note{{末 32 个查询的输出隐状态。RMS 按全部标量取均方根，比值为 L8 除以 L4。极值为最大绝对值，异常列按每百万个标量中，绝对值超过相应词元 RMS 六倍的个数计。}}
所有模型的 L8 均方根都高于 L4，极端分量比例未升高。分轮 RMSNorm 只多 4\,096 个参数。\texttt{{loop\_norm}} 的八对缩放向量相对差 $\|\gamma_2-\gamma_1\|_2/\|\gamma_1\|_2$ 在 {pct(min(gamma))} 至 {pct(max(gamma))} 之间。
\par\emphline{{与终评对照}}\quad 分轮归一化在逐次重算和末层共享下分别有 {c['n_negative']}/{c['n']}、{d['n_negative']}/{d['n']} 个种子取得更低的 CE。通道增益的差异支持两轮有不同尺度需求的解释，但不能证明它导致终评变化。
\sub{{有效秩与中心化检验}}
{table(['模型','$H_4$','$H_4^c$','$H_8$','$H_8^c$','$K_D$','$K_D^c$','$V_D$','$V_D^c$'],s_rows)}
\note{{取 $256\times159$ 个输入位置为行，每行 512 列，拼接各头。首轮 D 的键已应用 RoPE。上标 $c$ 为按列去均值。按奇异值归一化 $p_i=\sigma_i/\sum_j\sigma_j$，有效秩为 $\exp(-\sum_i p_i\log p_i)$。}}
五个模型的 $H_8/H_4$ 有效秩比在 $ {min(ratios):.3f}$ 至 $ {max(ratios):.3f}$ 之间。汇总谱只显示轻微集中，未见大幅坍缩。不同故事仍可能各自处于低维子空间，合并后掩盖局部差异。
"""

    def gradient(self):
        grad = {(r['variant'], r['physical'], r['group']): r for r in rows(self.art / 'P0-3/gradients.csv')}
        kv = {(r['variant'],r['physical'],r['group']):r for r in rows(self.art / 'P0-3/writer_gradients.csv')}
        tr = {(r['variant'],r['physical'],r['group'],int(r['step']),int(r['stories'])): r
              for r in rows(self.out / 'gradient_evolution.csv')}
        entries = []
        for m in ('loop','yoco','replay'):
            for l in 'ABCD':
                rec = [grad[m,l,k] for k in ('q','o','ffn')]
                entries.append([code(m) if l=='A' else '',l, *(number(r[f],fmt) for r in rec
                          for f,fmt in (('cosine','+.4f'),('norm_ratio','.3f')))])
        early, late = [number(tr['yoco','D','o',s,8]['cosine']) for s in (50,5000)]
        k,v = [number(kv['yoco','D',g]['kv_to_first'],'.3f') for g in ('k','v')]
        aggregate = number(grad['yoco','ALL','o']['cosine'])
        title = ['模型','物理层',r'$\rho_Q$',r'$R_Q$',r'$\rho_O$',r'$R_O$',r'$\rho_{\rm FFN}$',r'$R_{\rm FFN}$']
        return rf"""
\pageof{{9}}{{反向传播与证据边界}}{{共享权重时，哪些层的两轮梯度同向？}}
以数值相同的副本展开两次调用，对同一终损失分别求导，原梯度为 $g_1+g_2$。先在故事上平均梯度，再计算余弦 $\rho$ 与范数比 $R=\|g_1\|_2/\|g_2\|_2$。FFN 先拼接三个投影。
\plot{{.91}}{{report/gradient_evolution.pdf}}
\note{{实点为固定 8 篇故事跨检查点的输出投影 O，横轴等距。空心点为相同终步权重下扩至 64 篇的结果，包含原 8 篇。更早的检查点未补测 64 篇。}}
\sub{{种子 9 终步的分层梯度，64 篇故事共 2\,048 个目标}}
{table(title,entries,(4,8),9.5,11.6)}
\emphline{{局部与整体}}\quad 固定 8 篇上，\texttt{{yoco}} 的 D 层 $\rho_O$ 从第 50 步的 {early} 降到终步的 {late}。扩至 64 篇，拼接四层后的 $\rho_O$ 为 {aggregate}，A 至 C 却略低于零，接近正交。回放模型四层的 $\rho_O$ 都为正。
\par\emphline{{写入端的梯度}}\quad 首轮总梯度减去经 $H_4$ 回传的部分，得到经共享 KV 的路径梯度。对 \texttt{{yoco}} 的 D 层，K、V 两项路径范数除以各自总梯度范数为 {k} 和 {v}。两条路径可以抵消，该比值并非可相加的贡献率。
\note{{探针只描述种子 9，不能直接解释新种子的胜负反转。六篇文献对照需由小组复核，真实成员、贡献分工及工具使用说明留待成员确认。}}
"""

    def literature(self):
        literature = r"""
\clearpage\renewcommand{\sectiontag}{文献与对照设计}
\pdfbookmark[1]{循环深度、参数共享与 KV 来源}{page2}
{\sffamily\small\bfseries\color{jade}02\quad\rule[.35ex]{8mm}{.8pt}\quad 文献与对照设计\par}
\begingroup\renewcommand{\large}{\sffamily\color{navy}\fontsize{19}{25}\selectfont}
\input{../literature.tex}\endgroup
"""
        def v(name):
            rec = self.base[name]
            return f"{float(rec['params'])/1e6:.2f}M 参数、{float(rec['final_ppl']):.4f} PPL"
        return literature + rf"""
\sub{{等参数与等深度分别控制了什么？}}
种子 9 下，独立四层为 {v('std4')}，循环两轮的 \texttt{{loop}} 为 {v('loop')}。等参数下，增加四次调用改善了预测，却让 KV 翻倍。
\par 独立八层为 {v('std8')}。同为八次调用，独立层拥有更多可学习参数，终评仍优于五个循环消融组。这两组基准均未做多种子复验。
"""

    def build(self):
        text = '\n'.join((HEADER, self.intro(), self.literature(), self.time_and_window(), self.stability(),
                          self.benchmark(), self.attention(), self.geometry(), self.states(), self.gradient(),
                          r'\label{lastpage}\end{document}', ''))
        path = self.art / '补充报告.tex'
        path.write_text(text, encoding='utf-8')
        return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Unpacked project containing artifacts/ and DLOPT9/')
    print(Document(parser.parse_args().root).build())
