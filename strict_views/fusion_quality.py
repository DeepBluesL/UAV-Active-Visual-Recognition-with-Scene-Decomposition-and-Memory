"""Post hoc image sharpness controls. Only a scalar per observed crop is retained."""
from pathlib import Path
import numpy as np
from .protocol import read, write, digest, require
from .adaptive_fusion import OUT, PAPER, logistic
from .fusion_fit import identity, audit, training_rows
from .rq4 import STARTS, LEVELS, REGIMES

EXTENDED = ('sharpness','sharp_reliability','joint')


def sharpness(x):
    """Log ratio of RGB second and first absolute differences, on both axes."""
    import torch
    dx,dy = x.diff(dim=3),x.diff(dim=2)
    def avg(a,b):
        return .5*(a.abs().mean((1,2,3))+b.abs().mean((1,2,3)))
    a,b = avg(dx,dy),avg(dx.diff(dim=3),dy.diff(dim=2))
    return ((b+1e-5)/(a+1e-5)).log()


def collect(ids,levels,pixels):
    import torch
    from .rq4_fit import degrade,fit
    out = np.full((len(levels),len(pixels)),np.nan,np.float32)
    for part in np.array_split(ids,(len(ids)+191)//192):
        x = fit.minibatch(torch.from_numpy(pixels[part]).cuda())
        for i,side in enumerate(levels):
            out[i,part] = sharpness(degrade(x,side)).cpu().numpy()
    require(np.isfinite(out[:,ids]).all(),'Invalid sharpness')
    return out


def train():
    from .fusion_oof import init, CACHE, TRAIN_SIZES, ids_for
    scenes,_,_ = init()
    fits = read(OUT/'fits.json')
    require(fits['source']==identity(),'Source fits changed')
    log = fits['oof']
    audit(log)
    visible = np.load(CACHE/'boxes.npy')[0].reshape(-1,4).any(1)
    pixels = np.load(CACHE/'clean.npy',mmap_mode='r')
    ids = ids_for(scenes,np.ones(605,bool))
    quality = collect(ids[visible[ids]],TRAIN_SIZES,pixels)
    models = {}
    for omit,mode in enumerate(REGIMES):
        for f in range(3):
            key = f'{mode}_x{f}'
            info = log['folds'][key]
            weights = OUT/(key+'.npy')
            require(digest(weights)==info['verifier'],'Verifier mismatch')
            verifier = np.load(weights)
            for tag in ('18','50'):
                for seed in (42,43,44):
                    name = f'{mode}_{tag}_x{f}_{seed}'
                    path = OUT/(name+'.npz')
                    g,d,x,y,_ = training_rows(log['fits'][name],info['splits'],path,verifier,omit,f)
                    with np.load(path) as z:
                        sharp = ((quality[:,z['a']]+quality[:,z['b']])*.5).ravel()
                    diff = (g>=0)!=(d>=0)
                    require(np.isfinite(sharp).all() and
                            diff.sum()==sum(fits['models'][name]['disagreements']),
                            'Disagreement population changed')
                    design = np.column_stack((sharp,x))[diff]
                    wins = (d[diff]>=0)==y[diff]
                    offset = np.log(np.maximum(np.abs(d[diff].astype(float)),1e-10))-np.log(
                             np.maximum(np.abs(g[diff].astype(float)),1e-10))
                    models[name] = {k:logistic(design[:,:n],wins,offset,np.ones(len(wins)))
                                    for k,n in zip(EXTENDED,(1,5,8))}
    log = dict(models=models,source=digest(OUT/'fits.json'),code=digest(Path(__file__)),
               plan=digest(PAPER/'QUALITY.md'))
    write(OUT/'quality_fit.json',log)
    # The new coefficients are sealed before any held test pixels are accessed.
    test = collect(STARTS[visible[STARTS]],LEVELS,pixels)[:,STARTS]
    test[:,~visible[STARTS]] = 0.
    file = OUT/'sharpness.npz'
    np.savez_compressed(file,sharpness=test)
    write(OUT/'quality.json',dict(log,sha256=digest(file)))


def load_quality(folder):
    meta = read(folder/'quality.json')
    file = folder/'sharpness.npz'
    require(meta['source']==digest(folder/'fits.json') and meta['plan']==digest(PAPER/'QUALITY.md')
            and meta['code']==digest(Path(__file__)) and meta['sha256']==digest(file),
            'Changed quality control')
    with np.load(file) as z:
        q = z['sharpness']
    require(q.shape==(len(LEVELS),len(STARTS)) and np.isfinite(q).all(),'Bad quality packet')
    return q,meta['models']


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        train()
