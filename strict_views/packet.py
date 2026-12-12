"""Authenticate the full set of fits and condense probabilities into decisions."""
import argparse
import json
from pathlib import Path

import numpy as np

from .protocol import (OUT,TEST,LABELS,SEEDS,PRETRAINED,read,write,plan,digest,masks,require)
from .prepare import CACHE, pixel_identity
from .fit import code_identity, draw_modes
from .summarize import METHODS,LEVELS,RUNS,summarize


def predictions(data, valid):
    """A missing stream contributes no vote. Two missing streams yield Unknown."""
    n=valid.shape[1]
    require(valid.shape==(3,n) and np.all(~valid[1:] | valid[:1]), 'Invalid box state')
    result={}
    for key in ('xyz','frame','crop','geometry','aug_crop','aug_geometry'):
        p=data[key]
        fixed=key in ('xyz','frame')
        require(p.shape==(1 if fixed else 3,n,5) and (p>=0).all() and
                np.isfinite(p).all() and np.allclose(p.sum(-1),1.,atol=1e-5,rtol=0),
                f'Invalid probabilities: {key}')
        result[key]=p*(valid[:1] if fixed else valid)[:,:,None]
        if fixed:
            result[key]=np.broadcast_to(result[key],(3,n,5))
    result['fusion']=result['crop']+result['geometry']
    result['aug_fusion']=result['aug_crop']+result['aug_geometry']
    result['fusion_crop_only_noise']=result['crop']+result['geometry'][:1]
    result['fusion_coords_only_noise']=result['crop'][:1]+result['geometry']
    return np.stack([np.where(result[m].sum(2)>0,result[m].argmax(2),-1)
                     for m in METHODS],axis=1).astype(np.int8)


def collect(out):
    require(all((OUT/f'runs/{mode}{f}_{s}/manifest.json').exists()
                for mode,ss in SEEDS.items() for s in ss for f in range(3)),
            'Incomplete experiment. All 15 fits are required before scoring.')
    seal=read(CACHE/'complete.json')
    design=read(OUT/'split.json')
    require(digest(OUT/'split.json')==seal['split_sha256'] and seal['pixels']==pixel_identity(),
            'Frozen inputs changed')
    b=np.load(CACHE/'boxes.npy')
    visible=b[0].any(-1)
    require(design==json.loads(json.dumps(plan(visible))), 'Changed design')
    fit=np.array(design['training_scenes'])
    pred=np.full((len(RUNS),3,len(METHODS),len(TEST),605),-2,dtype=np.int8)
    upstream=np.full((len(RUNS),5,605),-1,dtype=np.int8)
    manifests={}
    for r,run in enumerate(RUNS):
        mode,seed=run.split('_')
        seed=int(seed)
        for f in range(3):
            folder=OUT/f'runs/{mode}{f}_{seed}'
            log=read(folder/'manifest.json')
            meta=log['identity']
            require((meta['axis'],meta['fold'],meta['seed'])==(mode,f,seed)
                    and meta['code']==code_identity() and meta['plan_sha256']==seal['split_sha256']
                    and meta['pixels_manifest_sha256']==digest(CACHE/'complete.json')
                    and meta['pretrained']==PRETRAINED, 'Fit provenance changed')
            require(set(log['sha256'])=={'upstream.pt','frame.pt','crop.pt','aug_crop.pt','probabilities.npz'}
                    and all(digest(folder/k)==v for k,v in log['sha256'].items()), 'Output digest mismatch')
            source,allowed,views=masks(visible,fit,mode,f)
            manifests[folder.name]=log
            with np.load(folder/'probabilities.npz',allow_pickle=False) as z:
                ids=z['ids']
                expected=(605*(TEST[:,None]-1)+np.flatnonzero(views)).ravel()
                require(np.array_equal(ids,expected) and np.array_equal(z['fit_ids'],np.flatnonzero(allowed))
                        and np.array_equal(z['up_fit_ids'],np.flatnonzero(source)), 'Unexpected fold membership')
                require(np.array_equal(z['train_noise'],draw_modes(b.reshape(3,-1,4),z['fit_ids'],seed)),
                        'Training mixture changed')
                valid=b.reshape(3,-1,4)[:,ids].any(2)
                result=predictions(z,valid)
                target=pred[r]
                require(np.all(target[...,views]==-2), 'Overwritten held-out view')
                target[...,views]=result.reshape(3,len(METHODS),len(TEST),-1)
                if mode!='matched':
                    require(np.array_equal(z['upstream_ids'],np.flatnonzero(np.tile(views,5))),
                            'Held-out clean crops changed')
                    up=z['upstream']
                    require(up.shape==(5*views.sum(),5) and np.all(up>=0)
                            and np.allclose(up.sum(1),1,atol=1e-5,rtol=0),'Upstream probabilities invalid')
                    upstream[r][:,views]=up.argmax(1).reshape(5,-1)
    out.mkdir(parents=True,exist_ok=True)
    packet=out/'predictions.npz'
    np.savez_compressed(packet,scenes=TEST,labels=LABELS[TEST-1],visible=visible[TEST-1],
                        runs=RUNS,methods=METHODS,levels=LEVELS,pred=pred,upstream=upstream)
    write(out/'split.json',design)
    write(out/'fits.json',{'inputs':seal,'fits':manifests,'packet_sha256':digest(packet),
                           'packet_code':digest(Path(__file__)),
                           'summary_code':digest(Path(__file__).with_name('summarize.py'))})
    report=summarize(packet)
    write(out/'results.json',report)
    print(report['primary'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=OUT/'checked')
    collect(cli.parse_args().out)
