"""Rebuild primary results independently from the archived decisions and view IDs."""
import argparse
import json
from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT/'docs'


def verify(folder):
    report = json.loads((folder/'results.json').read_bytes())
    with np.load(DOC/'strict_views/walks.npz') as z:
        histories = z['history'][:3]
        scenes = z['scenes']
    starts = ((scenes[:,None]-1)*605+np.arange(605)).ravel()
    if not np.all(histories[:,:,0]==starts):
        raise ValueError('Unpaired histories')
    with np.load(DOC/'gate_transfer/decisions.npz') as z:
        table = np.full((3,150*605+1),-2,int)
        table[:,-1] = -1
        for i in range(3):
            for f in range(3):
                key = f'x{f}_{i+42}'
                p = z[key+'_p50']
                ids = z[key+'_ids']
                if np.any(table[i,ids]!=-2):
                    raise ValueError('Overlapping folds')
                table[i,ids] = np.where(p.sum(1)>0,p.argmax(1),-1)
    with np.load(folder/'actions.npz') as z, np.load(folder/'cached.npz') as extra:
        ops = z['ops'][:,0,1]
        cached = extra['ops'][:,0,1]
    truth = np.array([0,1,3,2,4])[starts//605//30]
    q = table[np.arange(3)[:,None,None],histories]
    if (q<-1).any():
        raise ValueError('Missing frame')
    for omit,mode in enumerate(('all_train','omit_hatch_train')):
        sources = {'direct':ops[omit,0], 'sorted':ops[omit,1],
                   'visual_only':ops[omit,5], 'paired':ops[omit,9],
                   'cached_visual_only':cached[omit,0], 'cached_paired':cached[omit,2]}
        pred = {}
        for name,actions in sources.items():
            last = np.where(actions==0,np.arange(1,6),0).max(-1)
            pred[name] = q[np.arange(3)[None,:,None],np.arange(len(starts)),last]
        if not omit:
            h = ((starts//605)%30>=25)&(truth==0)
            a,b = pred['direct'][...,h],pred['sorted'][...,h]
            counts = [int(((a!=0)&(b==0)).sum()),int(((a==0)&(b!=0)).sum()),
                      int(((a==1)&(b==0)).sum()),int(((a==0)&(b==1)).sum())]
            if counts!=[2115,112,1495,107]:
                raise ValueError(f'Historical transitions differ {counts}')
        for split,subset in [('hard',(starts//605)%30>=25),('simple',(starts//605)%30<25)]:
            ok = subset & (truth!=0)
            if ok.sum()!=12100:
                raise ValueError('Expected 20 test scenes')
            ref = report[mode]['active18']['18to50'][split+'_no_hatch']
            acc = {k:(v[...,ok]==truth[ok]).sum(-1) for k,v in pred.items()}
            for name,count in acc.items():
                if count.sum()!=round(ref[name]['accuracy']*9*12100/100):
                    raise ValueError('Endpoint count differs')
            interaction = (acc['cached_paired'] - acc['cached_visual_only']
                           - acc['paired'] + acc['visual_only'])
            saved = ref['cached_paired']['gate_effect_difference_vs_crop']
            if not np.allclose(np.array(saved['grid'])*121,interaction):
                raise ValueError('Incorrect difference in gate gains')
            for name in ('paired','cached_paired'):
                for base in ('direct','sorted',name.replace('paired','visual_only')):
                    delta = acc[name]-acc[base]
                    result = ref[name]['vs_'+base]
                    if not np.array_equal(np.rint(np.array(result['grid'])*121),delta):
                        raise ValueError('Incorrect seed-pair gain')
                    if not np.allclose(delta.mean(0)/121,result['by_seed']):
                        raise ValueError('Incorrect seed aggregation')
            print(mode,split,'correct / 108900',{k:int(v.sum()) for k,v in acc.items()})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local',action='store_true')
    verify((ROOT/'output' if parser.parse_args().local else DOC)/'reliable_gate')
