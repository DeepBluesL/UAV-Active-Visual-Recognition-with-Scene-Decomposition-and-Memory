"""Remove each stacking group's labels from the temperature used on that group."""
from pathlib import Path
import numpy as np

from .adaptive_fusion import OUT, PAPER, fit_router, logistic
from .protocol import digest, read, write, require, LABELS, bands
from .fusion_fit import audit, training_rows
from .rq4 import REGIMES


def nested_scores(crop,visible,folds,f,omit):
    import torch
    from .reliable_fit import ids_for, ridge, calibrate

    def views(scenes):
        rows = ids_for(np.asarray(scenes),bands('x',f)[0])
        return rows[visible[rows]]
    groups = [views(v['valid']) for v in folds]
    labels = torch.as_tensor(LABELS,device='cuda')
    def predict(train,valid,levels):
        w,b,classes = ridge(crop[0,train],labels[train//605])
        require(classes.tolist()==list(range(omit,5)),'Class missing in nested split')
        return np.stack([(crop[i,valid]@w+b).cpu().numpy() for i in range(levels)])

    out = np.zeros((3,len(visible),5),np.float32)
    inverse = []
    for i,valid in enumerate(groups):
        inner = [group for j,group in enumerate(groups) if i!=j]
        train = np.concatenate(inner)
        require(not np.intersect1d(train,valid).size,'Calibration overlap')
        raw = np.concatenate([predict(np.concatenate(inner[:j]+inner[j+1:]),v,1)[0]
                              for j,v in enumerate(inner)])
        beta = calibrate(raw.astype(float),LABELS[train//605]-omit)
        inverse.append(beta)
        out[:,valid,omit:] = predict(train,valid,3)*beta
    return out,inverse


def train():
    from .fusion_oof import init,CACHE,ids_for,crops,TRAIN_SIZES
    from .fusion_quality import collect
    scenes,_,_ = init()
    log = read(OUT/'fits.json')['oof']
    audit(log)
    visible = np.load(CACHE/'boxes.npy')[0].reshape(-1,4).any(1)
    pixels = np.load(CACHE/'clean.npy',mmap_mode='r')
    ids = ids_for(scenes,np.ones(605,bool))
    quality = collect(ids[visible[ids]],TRAIN_SIZES,pixels)
    crop = crops(pixels,ids[visible[ids]])
    result = dict(models={},temperatures={},source=digest(OUT/'fits.json'),
                  code=digest(Path(__file__)),plan=digest(PAPER/'NESTED.md'))
    for omit,mode in enumerate(REGIMES):
        for f in range(3):
            key = f'{mode}_x{f}'
            splits = log['folds'][key]['splits']
            verifier,beta = nested_scores(crop,visible,splits,f,omit)
            result['temperatures'][key] = beta
            for tag in ('18','50'):
                for seed in (42,43,44):
                    name = f'{mode}_{tag}_x{f}_{seed}'
                    path = OUT/(name+'.npz')
                    g,d,x,y,c = training_rows(log['fits'][name],splits,path,verifier,omit,f)
                    fit = fit_router(g,d,x,y,c)
                    with np.load(path) as z:
                        a,b = z['a'],z['b']
                        sharp = ((quality[:,a]+quality[:,b])*.5).ravel()
                    sel = (g>=0)!=(d>=0)
                    z = np.column_stack((sharp,x))[sel]
                    offset = np.log(np.maximum(np.abs(d[sel].astype(float)),1e-10))-np.log(
                             np.maximum(np.abs(g[sel].astype(float)),1e-10))
                    joint = logistic(z,(d[sel]>=0)==y[sel],offset,np.ones(len(z)))
                    result['models'][name] = dict(fixed=fit['fixed'],scores=fit['models']['adaptive'],
                                                 joint=joint)
            print(key,'nested calibration',beta,flush=True)
    write(OUT/'nested.json',result)


def load_nested(folder):
    data = read(folder/'nested.json')
    require(data['source']==digest(folder/'fits.json') and data['code']==digest(Path(__file__))
            and data['plan']==digest(PAPER/'NESTED.md'),'Changed nested fits')
    return data['models']


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        train()
