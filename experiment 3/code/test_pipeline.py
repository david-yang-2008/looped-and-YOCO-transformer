"""No GPU. All synthetic training and report checks live in temporary directories."""
import csv, math, tempfile, unittest, zipfile
import contextlib, signal, io
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
import torch, numpy as np
import run, report, train
from train import fit,TINY,atomic,read
from model import ARMS,kv_bytes

def rows(f):
    with f.open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))

def fake(arm,seed,ce):
    return dict(arm=arm,seed=seed,final_ce=ce,final_ppl=math.exp(ce),gpu='mock',torch='mock',
        protocol='task3-test-aggregation-only',train_sha256='mock',validation_sha256='mock',
        precision='bf16',tokens=163840000,steps=5000,seq=512,global_batch=64,
        batch=4,accum=16,monitor=64,final=192,final_targets=98304,success=True,
        median_tok_s=1,seconds=1,clip_rate=0,peak_mib=1,params=33169920+len(ARMS[arm].split)*512**2,
        kv_mib_bf16=kv_bytes(arm)/2**20)

class Pipeline(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root=Path(td.name)/'runs'
        self.root.mkdir()
        rng=np.random.default_rng(13)
        self.arrays=[rng.integers(0,128,size=n,dtype=np.uint16) for n in
           (TINY.n*TINY.steps+1,(TINY.monitor+TINY.final)*TINY.seq+1)]

    def fit(self,arm,root=None,stop=lambda:False):
        return fit(arm,9,root or self.root,self.arrays,stop,lambda *args:None,TINY)

    def test_tiny_all(self):
        for arm in ARMS:
            r=self.fit(arm)
            self.assertEqual(r,self.fit(arm))
            self.assertEqual(r['tokens'],TINY.n*TINY.steps)
            b=rows(self.root/(arm+'_s9')/'blocks.csv')
            self.assertEqual(len(b),4)
            self.assertEqual(int(b[0]['first_target']),145)
            self.assertEqual(int(b[-1]['last_target']),432)
            self.assertAlmostEqual(math.exp(r['final_ce']),r['final_ppl'])
        report.build(self.root)
        self.assertTrue(all(r['n']=='0' for r in rows(self.root/'summary.csv')))
        target=self.root.parent/'results.zip'
        run.pack(self.root,target)
        with zipfile.ZipFile(target) as z:
            self.assertIn('runs/WS_s9/blocks.csv',z.namelist())
            self.assertFalse(any(s.endswith(('.pt','.bin')) for s in z.namelist()))

    def test_resume_including_tail(self):
        ref=self.fit('WS')
        def weights(root):
            return torch.load(root/'WS_s9/weights.pt',map_location='cpu',weights_only=True)['model']
        for n in [0,2,TINY.steps]:
            path=self.root.parent/str(n)
            flags=iter([False]*n+[True])
            self.assertIsNone(self.fit('WS',path,lambda:next(flags)))
            if n:
                (path/'WS_s9/metrics.csv').write_text('truncated',encoding='ascii')
            got=self.fit('WS',path)
            self.assertEqual(ref['final_ce'],got['final_ce'])
            self.assertEqual(len(rows(path/'WS_s9/metrics.csv')),TINY.steps)
            torch.testing.assert_close(weights(path),weights(self.root),rtol=0,atol=0)
            if n==2:
                (path/'WS_s9/blocks.csv').write_text('modified')
                with self.assertRaises(ValueError): self.fit('WS',path)

    def test_pairing(self):
        report.build(self.root)
        for seed in [9,19]:
            for arm,ce in zip(('R','W','S','WS','C','D'),(1.,1.1,.98,1.03,1.15,1.07)):
                p=self.root/f'{arm}_s{seed}'
                p.mkdir()
                atomic(p/'done.json',fake(arm,seed,ce))
        report.build(self.root)
        summary={r['contrast']:r for r in rows(self.root/'summary.csv')}
        self.assertEqual(summary['WS-D']['wins'],'2')
        self.assertEqual(summary['F-WS']['n'],'0')
        self.assertAlmostEqual(float(summary[report.INTERACTION]['mean_delta_ce']),-.05)
        p=self.root/'WS_s19'/'done.json'
        for field,wrong in [('gpu','different'),('tokens',2),('final_ppl',123),('steps',3),
                            ('protocol','SYNTHETIC-1'),('train_sha256','other'),('params',1)]:
            d=fake('WS',19,1.03)
            d[field]=wrong
            atomic(p,d)
            report.build(self.root)
            row=next(r for r in rows(self.root/'summary.csv') if r['contrast']=='WS-D')
            self.assertEqual(row['n'],'1')

    def test_budgets(self):
        self.assertEqual(run.budget(2.53,8,15,0),445*60)
        for args in [(8,8,0),(8,6,350),(0,6,0),(8,6,-1),(float('nan'),1,0)]:
            with self.assertRaises(ValueError):run.budget(*args,0)
        for plan,n in [('core',12),('full',18),('extra',21)]:
            jobs=sum(run.batches(plan),[])
            self.assertEqual(len(jobs),n)
            self.assertEqual(len(set(jobs)),n)
            self.assertEqual(jobs[:4],[('R',9),('W',9),('WS',9),('D',9)])
        self.assertLess(run.estimate('W',{'W':[900]}),run.estimate('W',{'W':[1200]}))

    def test_mock_queue(self):
        launches=[]
        def fakefit(arm,seed,root,arrays,stop,progress):
            d=root/f'{arm}_s{seed}'
            d.mkdir(exist_ok=True)
            if not (d/'done.json').exists():
                launches.append((arm,seed))
                atomic(d/'config.json',{})
                atomic(d/'done.json',fake(arm,seed,1.))
            return read(d/'done.json')
        with contextlib.ExitStack() as ctx:
            ctx.enter_context(contextlib.redirect_stdout(io.StringIO()))
            ctx.enter_context(patch.object(signal,'signal'))
            ctx.enter_context(patch.object(run,'ROOT',self.root))
            ctx.enter_context(patch.object(run,'HERE',self.root.parent))
            ctx.enter_context(patch.object(run,'single_writer',lambda _:contextlib.nullcontext()))
            ctx.enter_context(patch.object(run,'check',lambda: self.arrays))
            ctx.enter_context(patch.object(run,'fit',fakefit))
            ctx.enter_context(patch.object(run.shutil,'disk_usage',lambda _:SimpleNamespace(free=9*2**30)))
            ctx.enter_context(patch.object(torch.cuda,'empty_cache'))
            ctx.enter_context(patch.object(run,'pack'))
            ctx.enter_context(patch.object(run.gc,'collect'))
            a=SimpleNamespace(rate=2.53,hours=8.,used_min=15,plan='full')
            run.run(a)
            self.assertEqual(launches,sum(run.batches('full'),[]))
            t=read(self.root/'session.json')['cutoff']
            a.used_min=1
            run.run(a)
            self.assertEqual(t,read(self.root/'session.json')['cutoff'])
            self.assertEqual(len(launches),18)
            a.plan='extra'
            a.used_min=458.9
            run.run(a)
            self.assertEqual(read(self.root/'status.json')['phase'],'paused_before_group')
            self.assertEqual(len(launches),18)

if __name__=='__main__':
    unittest.main()

