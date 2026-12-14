"""Fit frozen-feature heads and source-only fusion rules without decoding a held scene."""
import time
import numpy as np
from threadpoolctl import threadpool_limits

from .. import fit
import torch
from ..adaptive_fusion import OUT as PREV, PAPER as BASE, logistic, fit_router
from ..fusion_fit import audit, identity as parent_identity, training_rows
from ..reliable_fit import fit_support
from ..reliability import REGIMES
from ..fusion_nested import nested_scores
from .common import (OUT, CHECKPOINTS, MODELS, SCALES, SEEDS, TEST, TRAIN_LEVELS, TEST_LEVELS,
                     bands, cohort, indices, identity, index_digest, LABELS, validate_pixels,
                     visible, require, sha, read, write)


def load_embeddings(name,scale,test=False):
    folder = OUT/'embeddings'/f'{name}_{scale}_{"test" if test else "train"}'
    log = read(folder/'record.json')
    cfg = log['signature']
    require(cfg['inputs']==identity('vision','embed') and cfg['weights']==CHECKPOINTS[name][1]
            and cfg['levels']==list(TEST_LEVELS if test else TRAIN_LEVELS)
            and cfg['name']==name and all(sha(folder/k)==v for k,v in log['files'].items()),
            'Embedding cache failed audit')
    if test:
        require(cfg['fits']==sha(OUT/'fits.json'),'Changed training fits')
    rows = np.load(folder/'rows.npy')
    populations = TEST if test else cohort()[0]
    ids = indices(populations,np.ones(605,bool))
    require(np.array_equal(rows,ids[visible()[ids]]),'Incorrect crop support')
    x = np.load(folder/'features.npy',mmap_mode='r')
    q = np.load(folder/'sharpness.npy')
    require(x.shape==(len(cfg['levels']),len(rows),CHECKPOINTS[name][2])
            and q.shape==x.shape[:2],'Incorrect feature dimensions')
    return rows,x,q,log


def learn(record,splits,key,verifier,clarity,omit,fold):
    path = PREV/(key+'.npz')
    g,d,x,y,level = training_rows(record,splits,path,verifier,omit,fold)
    with np.load(path) as z:
        q = ((clarity[:,z['a']]+clarity[:,z['b']])*.5).ravel()
    require(np.isfinite(q).all(),'Missing sharpness')
    base = fit_router(g,d,x,y,level)
    sel = (g>=0)!=(d>=0)
    wins = (d[sel]>=0)==y[sel]
    offset = (np.log(np.maximum(abs(d[sel].astype(float)),1e-10))-
              np.log(np.maximum(abs(g[sel].astype(float)),1e-10)))
    design = np.column_stack((q,x))[sel]
    for k,n in [('sharp',1),('joint',8)]:
        base['models'][k] = logistic(design[:,:n],wins,offset,np.ones(len(wins)))
    return base


def fit_model(name,scale,oof):
    rows,features,sharpness,log = load_embeddings(name,scale)
    eligible = visible()
    scenes,groups = cohort()
    crop = torch.full((3,len(eligible),features.shape[-1]),float('nan'),device='cuda')
    crop[:,rows] = torch.tensor(features,device='cuda')
    q = np.full((3,len(eligible)),np.nan,np.float32)
    q[:,rows] = sharpness
    heads = {}
    row = dict(embedding=log,support={},routers={})
    for omit,mode in enumerate(REGIMES):
        source = scenes[LABELS[scenes-1]!=0] if omit else scenes
        for f in range(3):
            key = f'{mode}_x{f}'
            folds = oof['folds'][key]['splits']
            ids = indices(source,bands('x',f)[0])
            use = np.zeros(len(eligible),bool)
            use[ids] = eligible[ids]
            train_ids = np.flatnonzero(use)
            require(not np.isin(train_ids//605+1,TEST).any(),'Held crop in ridge fit')
            state,meta = fit_support(crop[0,train_ids],train_ids,groups)
            require(meta['classes']==list(range(omit,5)) and
                    [np.unique(groups[np.array(z['valid'])-1]).tolist() for z in folds]==meta['groups'],
                    'Head coverage or calibration group mismatch')
            for field in ('coef','bias'):
                heads[key+'_'+field] = state[field].numpy()
            logits,inverse = nested_scores(crop,eligible,folds,f,omit)
            meta.update(n=len(train_ids),rows=index_digest(use),nested=inverse)
            row['support'][key] = meta
            for source_tag in ('18','50'):
                for seed in SEEDS:
                    item = f'{mode}_{source_tag}_x{f}_{seed}'
                    row['routers'][item] = learn(oof['fits'][item],folds,item,logits,q,omit,f)
    return row,heads


@torch.inference_mode()
def run():
    fit.configure()
    validate_pixels('boxes.npy')
    parent = read(BASE/'fits.json')
    require(parent['source']==parent_identity(),'Changed source experiment')
    audit(parent['oof'])
    info = dict(inputs=identity('embed','vision','train'),torch=str(torch.__version__),
                numpy=str(np.__version__),models={})
    archive = {}
    for scale in SCALES:
        for name in MODELS:
            t = time.perf_counter()
            prefix = name+'_'+scale
            row,heads = fit_model(name,scale,parent['oof'])
            info['models'][prefix] = row
            archive.update((prefix+'_'+k,v) for k,v in heads.items())
            print(prefix,len(row['routers']),'routers fitted',round(time.perf_counter()-t,2),'s',flush=True)
    file = OUT/'heads.npz'
    np.savez_compressed(file,**archive)
    info['heads'] = sha(file)
    write(OUT/'fits.json',info)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
