"""Fit fusion models from out-of-background training records without test replay."""
import numpy as np

from .adaptive_fusion import (OUT,PAPER,FIELDS,GRID,PENALTY,fit_router,evidence)
from .protocol import ROOT,TEST,LABELS,bands,digest,read,write,require
from .reliability import cohort, REGIMES
from .rq4 import PAPER as RQ4


def identity():
    names = ['strict_views/'+s+'.py' for s in (
        'adaptive_fusion','fusion_fit','fusion_oof','rq4_fit','rq4_replay','rq4_report',
        'reliable_fit','crossover','active','transfer','transfer_metrics','protocol')]
    names += ['docs/adaptive_fusion/PLAN.md','docs/rq4/manifest.json',
              'docs/rq4/results.json','docs/reliable_gate/fits.json',
              'docs/gate_transfer/fits.json','docs/strict_views/context_edges.json']
    return {key:digest(ROOT/key) for key in names}


def audit(log):
    require(log['plan']==digest(PAPER/'PLAN.md') and log['sizes']==[128,32,8]
            and log['code']==digest(ROOT/'strict_views/fusion_oof.py')
            and len(log['fits'])==36 and len(log['folds'])==6,'Incomplete OOF run')
    ref = read(RQ4/'manifest.json')['calibration']
    for omit,mode in enumerate(REGIMES):
        scenes,bg = cohort(omit)
        require(not np.intersect1d(bg[scenes-1],bg[TEST-1]).size,'Test background leak')
        for f in range(3):
            key = f'{mode}_x{f}'
            splits = log['folds'][key]['splits']
            require(len(splits)==4,'Expected four held groups')
            held = []
            for i,split in enumerate(splits):
                a,b = np.array(split['train']),np.array(split['valid'])
                require(np.array_equal(np.sort(np.r_[a,b]),scenes)
                        and not np.intersect1d(bg[a-1],bg[b-1]).size
                        and np.unique(bg[b-1]).tolist()==ref[key]['groups'][i],
                        'Invalid cross-fitting manifest')
                held.extend(b.tolist())
            require(sorted(held)==scenes.tolist(),'OOF coverage mismatch')


def training_rows(record,split,path,verifier,omit,f):
    require(digest(path)==record['sha256'],'Changed held gate rows')
    with np.load(path) as data:
        a,b,p,g = (data[k] for k in ('a','b','prob','gate'))
    require(len(a)==sum(record['n'])==len(g) and len(record['n'])==4 and
            (a//605==b//605).all() and bands('x',f)[0][np.r_[a,b]%605].all(),
            'Bad OOF endpoint')
    for rows,s in zip(np.split(a,np.cumsum(record['n'])[:-1]),split):
        require(np.isin(rows//605+1,s['valid']).all(),'In-sample gate prediction')
    truth = LABELS[a//605]
    po,pn = p[a],p[b]
    y = pn.argmax(1)==truth
    require(np.all(y^(po.argmax(1)==truth)) and np.all(po.sum(1)>0) and
            np.all(pn.sum(1)>0),'Invalid preference target')
    values = [evidence(g,v[a],v[b],po,pn,omit) for v in verifier]
    d,x = [np.concatenate(z) for z in zip(*values)]
    return np.tile(g,3),d,x,np.tile(y,3),np.repeat(np.arange(3),len(g))


def fit():
    log = read(OUT/'oof.json')
    audit(log)
    result = dict(source=identity(),oof=log,fields=list(FIELDS),penalty=PENALTY,
                  grid=[float(w) if np.isfinite(w) else 'V' for w in GRID],models={})
    for omit,mode in enumerate(REGIMES):
        for f in range(3):
            key = f'{mode}_x{f}'
            entry = log['folds'][key]
            file = OUT/(key+'.npy')
            require(digest(file)==entry['verifier'],'Changed held verifier')
            verifier = np.load(file)
            for arch in ('18','50'):
                for seed in (42,43,44):
                    name = f'{mode}_{arch}_x{f}_{seed}'
                    inputs = training_rows(log['fits'][name],entry['splits'],OUT/(name+'.npz'),
                                           verifier,omit,f)
                    result['models'][name] = fit_router(*inputs)
            print(key,'trained',flush=True)
    write(OUT/'fits.json',result)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        fit()
