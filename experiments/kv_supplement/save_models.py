"""Create separate, evaluation-only copies of terminal models for off-instance storage."""
from common import *
import torch
def export():
    result={}
    folder=ROOT/'terminal_models'
    folder.mkdir(exist_ok=True)
    for p in sorted(OUT.glob('P[12]-*_s*/last.pt')):
        info=read(p.parent/'summary.json')
        assert info['success'] and info['steps']==5000 and sha(p)==info['checkpoint_sha256']
        data=torch.load(p,weights_only=True,map_location='cpu')
        assert data['step']==5000 and data['config']['seed']==info['seed'] and data['config']['variant']==info['variant']
        target=folder/(p.parent.name+'.pt')
        tmp=target.with_suffix('.part')
        torch.save({n:data[n] for n in ('model','step','config')},tmp)
        verify=torch.load(tmp,weights_only=True,map_location='cpu')
        assert verify['model'].keys()==data['model'].keys() and all(torch.equal(v,verify['model'][k]) for k,v in data['model'].items())
        tmp.replace(target)
        del verify,data
        result[target.name]={'bytes':target.stat().st_size,'sha256':sha(target),'source_sha256':info['checkpoint_sha256'],'ce':info['final_ce'],'ppl':info['final_ppl']}
    assert len(result)==12
    atomic(folder/'manifest.json',result)
    print('Saved and verified',len(result),sum(r['bytes'] for r in result.values()),sha(folder/'manifest.json'))
if __name__=='__main__':export()
