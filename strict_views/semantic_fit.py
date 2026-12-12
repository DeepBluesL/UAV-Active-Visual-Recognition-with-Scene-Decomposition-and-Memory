"""Train all pre-specified ablations before access to held crop maps."""
from pathlib import Path
import numpy as np

from .adaptive_fusion import (OUT as PREV, PAPER as PARENT, logistic, PENALTY)
from .fusion_fit import audit, identity, training_rows
from .fusion_nested import load_nested
from .semantic_evidence import OUT, PAPER, FIELDS, SUBSETS, signals, subset
from .protocol import read, digest, write, require, LABELS, ROOT
from .rq4 import REGIMES


def sources():
    paths = [ROOT/'strict_views'/f'{k}.py' for k in
             ('semantic_maps','semantic_fit','semantic_evidence','fusion_quality','fusion_nested')]
    paths += [PAPER/'PLAN.md',PARENT/'fits.json',PARENT/'nested.json',PARENT/'quality.json']
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}


def fit_one(data,key,row,splits,omit,f):
    file = PREV/(key+'.npz')
    training_rows(row,splits,file,data[0],omit,f)
    with np.load(file) as z:
        a,b,p,g = (z[k] for k in ('a','b','prob','gate'))
    y = p[b].argmax(1)==LABELS[a//605]
    items = []
    for i in range(3):
        def frame(ids):
            return tuple(array[i,ids] for array in data)
        d,_,blocks = signals(g,frame(a),frame(b),p[a],p[b],omit)
        sel = (d>=0)!=(g>=0)
        offset = np.log(np.maximum(np.abs(d[sel].astype(float)),1e-10))-np.log(
                 np.maximum(np.abs(g[sel].astype(float)),1e-10))
        items.append((offset,(d[sel]>=0)==y[sel],{k:z[sel] for k,z in blocks.items()}))
    offset,wins = [np.concatenate(z) for z in list(zip(*items))[:2]]
    blocks = {k:np.vstack([z[2][k] for z in items]) for k in items[0][2]}
    return {name:logistic(subset(blocks,name),wins,offset,np.ones(len(wins))) for name in SUBSETS}


def run():
    old = read(PARENT/'fits.json')
    require(old['source']==identity(),'Changed source fits')
    log = old['oof']
    audit(log)
    nested = load_nested(PARENT)
    train = read(OUT/'train.json')
    require(train['plan']==digest(PAPER/'PLAN.md') and train['nested']==digest(PARENT/'nested.json')
            and train['code']==digest(Path(__file__).with_name('semantic_maps.py')),'Wrong maps')
    record = dict(train=digest(OUT/'train.json'),source=sources(),fields=FIELDS,models={},
                  penalty=PENALTY,max_base_drift=0.)
    for omit,mode in enumerate(REGIMES):
        for f in range(3):
            k = f'{mode}_x{f}'
            path = OUT/f'train_{omit*3+f}.npz'
            require(digest(path)==train['files'][path.name],'Changed training maps')
            with np.load(path) as z:
                data = tuple(z[x] for x in ('scores','clarity','residual','scale'))
            for source in ('18','50'):
                for seed in (42,43,44):
                    key = f'{mode}_{source}_x{f}_{seed}'
                    fits = fit_one(data,key,log['fits'][key],log['folds'][k]['splits'],omit,f)
                    prior = nested[key]['joint']
                    drift = max(np.max(np.abs(np.array(prior[t])-fits['base'][t])) for t in prior)
                    require(drift<.001,f'Baseline drift {drift}')
                    record['max_base_drift'] = max(record['max_base_drift'],float(drift))
                    fits['base'] = prior
                    record['models'][key] = fits
            print(k,record['max_base_drift'],flush=True)
    write(OUT/'models.json',record)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        run()
