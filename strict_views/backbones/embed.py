"""Extract frozen embeddings. Separate training and held runs with a fit-record guard."""
import argparse
import time
import numpy as np

from .vision import encoder, setup, profile, fit, torch, F
from .common import (CACHE, OUT, MODELS, SCALES, TRAIN_LEVELS, TEST_LEVELS, TEST, CHECKPOINTS,
                     indices, cohort, side, visible, identity, validate_pixels, read, require, sha, write)
from ..rq4_fit import degrade
from ..fusion_quality import sharpness


def cache_key(name,scale,test):
    return OUT/'embeddings'/f'{name}_{scale}_{"test" if test else "train"}'


@torch.inference_mode()
def extract(name,scale,test,pixels,rows,env):
    folder = cache_key(name,scale,test)
    folder.mkdir(parents=True,exist_ok=True)
    levels = TEST_LEVELS if test else TRAIN_LEVELS
    signature = dict(inputs=identity('vision','embed'),name=name,size=side(name,scale),
                     weights=CHECKPOINTS[name][1],levels=list(levels),environment=env)
    if test:
        fits = OUT/'fits.json'
        require(read(fits)['inputs']==identity('embed','vision','train'),
                'Fit archive required before held feature extraction')
        signature['fits'] = sha(fits)
    log = folder/'record.json'
    if log.exists():
        prev = read(log)
        require(prev['signature']==signature and all(sha(folder/k)==v for k,v in prev['files'].items()),
                f'Changed cache for {folder.name}')
        print('checked',folder.name,flush=True)
        return
    net = encoder(name,scale)
    timing = None if test else profile(net)
    t0 = time.perf_counter()
    data = np.empty((len(levels),len(rows),CHECKPOINTS[name][2]),np.float32)
    clarity = np.empty(data.shape[:2],np.float32)
    for ix in np.array_split(np.arange(len(rows)),(len(rows)+191)//192):
        images = fit.minibatch(torch.from_numpy(pixels[rows[ix]]).cuda())
        for i,level in enumerate(levels):
            z = degrade(images,level)
            data[i,ix] = F.normalize(net(z),dim=1).cpu().numpy()
            clarity[i,ix] = sharpness(z).cpu().numpy()
    require(np.allclose(np.linalg.norm(data,axis=2),1,atol=1e-5)
            and np.isfinite(clarity).all(),'Bad embeddings')
    files = {}
    for key,x in [('rows.npy',rows),('features.npy',data),('sharpness.npy',clarity)]:
        np.save(folder/key,x,allow_pickle=False)
        files[key] = sha(folder/key)
    write(log,dict(signature=signature,n=len(rows),files=files,profile=timing))
    print(folder.name,data.shape,round(time.perf_counter()-t0,2),'s',flush=True)


def run(test):
    env = setup()
    validate_pixels('boxes.npy','clean.npy')
    scenes,_ = cohort()
    ids = indices(TEST if test else scenes,np.ones(605,bool))
    rows = ids[visible()[ids]]
    require(np.isin(rows//605+1,TEST).all()==test and np.all(np.isin(rows//605+1,TEST)==test),
            'Incorrect stage rows')
    pixels = np.load(CACHE/'clean.npy',mmap_mode='r')
    for scale in SCALES:
        for name in MODELS:
            extract(name,scale,test,pixels,rows,env)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test',action='store_true')
    run(parser.parse_args().test)
