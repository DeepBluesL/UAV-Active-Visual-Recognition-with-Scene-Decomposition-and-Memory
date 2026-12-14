"""Matched upstream fine-tuning on the isolated vehicle images only."""
import argparse
import time
import numpy as np

from .vision import fit, torch, classifier, setup
from .common import (CACHE, OUT, MODELS, SEEDS, CHECKPOINTS, TEST, indices, cohort, identity,
                     bands, index_digest, validate_pixels, visible, read, require, sha, write)

DIRECTORY = OUT/'classifiers'


def runs():
    for name in MODELS:
        for seed in SEEDS:
            for f in range(3):
                yield name,seed,f,f'{name}_x{f}_{seed}'


def train():
    env = setup()
    cohort()
    validate_pixels('upstream.npy')
    pixels = np.load(CACHE/'upstream.npy',mmap_mode='r')
    require(pixels.shape==(3025,128,128,3),'Wrong isolated training set')
    DIRECTORY.mkdir(exist_ok=True,parents=True)
    source = identity('vision','proposals')
    report = dict(inputs=source,environment=env,epochs=8,lr=.0003,fits={})
    for name,seed,f,key in runs():
        start = time.perf_counter()
        allowed,held = bands('x',f)
        mask = np.tile(allowed,5)
        ids = np.flatnonzero(mask)
        require(not held[ids%605].any(),'Held view in proposal training')
        signature = dict(inputs=source,env=env,seed=seed,fold=f,n=len(ids),
                         rows=index_digest(mask),weights=CHECKPOINTS[name][1])
        log,path = DIRECTORY/(key+'.json'),DIRECTORY/(key+'.pt')
        if log.is_file():
            entry = read(log)
            require(entry['signature']==signature and entry['sha256']==sha(path),'Changed classifier')
        else:
            net = classifier(name,seed)
            loss = fit.train(net,torch.from_numpy(pixels[ids]).cuda(),ids//605,8,.0003,seed)
            torch.save(net.state_dict(),path)
            del net
            entry = dict(signature=signature,loss=loss,sha256=sha(path))
            write(log,entry)
        report['fits'][key] = entry
        print(key,'training loss',round(entry['loss'][-1],5),round(time.perf_counter()-start,2),'s',
              flush=True)
    write(OUT/'classifiers.json',report)


@torch.inference_mode()
def predict():
    setup()
    validate_pixels('clean.npy','boxes.npy')
    cohort()
    records = read(OUT/'classifiers.json')
    require(records['inputs']==identity('vision','proposals')
            and len(records['fits'])==36 and (OUT/'fits.json').is_file(),
            'Finish all fits before held proposal predictions')
    pixels = np.load(CACHE/'clean.npy',mmap_mode='r')
    valid = visible()
    ids = indices(TEST,np.ones(605,bool))
    packet = np.full((len(MODELS),3,len(ids),5),np.nan,np.float32)
    packet[:,:,~valid[ids]] = 0
    for name,seed,f,key in runs():
        path = DIRECTORY/(key+'.pt')
        require(sha(path)==records['fits'][key]['sha256'],'Changed weights')
        net = classifier(name,seed)
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        keep = bands('x',f)[1][ids%605]&valid[ids]
        z = packet[MODELS.index(name),seed-42]
        require(np.isnan(z[keep]).all(),'Repeated prediction')
        z[keep] = fit.predict(net,pixels,ids[keep])
        del net
        if f==2:
            print(name,seed,'held spatial bands complete',flush=True)
    require(np.isfinite(packet).all() and np.allclose(packet.sum(-1),valid[ids],atol=2e-6),
            'Missing proposal or changed visibility')
    path = OUT/'proposals.npz'
    np.savez_compressed(path,prob=packet)
    write(OUT/'proposal_log.json',dict(sha256=sha(path),source=sha(OUT/'classifiers.json'),
                                       inputs=records['inputs']))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--test',action='store_true')
    predict() if p.parse_args().test else train()
