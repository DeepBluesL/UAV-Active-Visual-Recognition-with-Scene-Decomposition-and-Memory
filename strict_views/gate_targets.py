"""Post hoc: cross training scores and correctness targets on identical walk inputs."""
from pathlib import Path, PureWindowsPath

import numpy as np
import torch

from . import fit
from .active import REPEATS, configure, features, gate_examples, seed_all, FeatureGate
from .crossover import Sample, predict_rows, trace, train_gate, maxdiff, network, fit as fit_binary
from .prepare import identity, CACHE
from .protocol import (ROOT, OUT, DOCS, TEST, WEIGHTS, PRETRAINED, partition,
                       bands, read, write, require, digest)
from .shadow import SAVE, PAPER, ids_for


def classifiers():
    meta = read(ROOT/'output/demo/training.json')
    require(len(meta['train_files'])==2420 and meta['seed']==42 and
            meta['pretrained_sha256']==digest(WEIGHTS)==PRETRAINED,'Legacy cohort mismatch')
    ids = []
    for name in meta['train_files']:
        label,v,_ = identity(PureWindowsPath(name).name)
        ids.append(label*605+v)
    require(len(set(ids))==2420,'Duplicate upstream rows')
    fit.MEAN = torch.tensor([.485,.456,.406],device='cuda').view(1,3,1,1)
    fit.STD = torch.tensor([.229,.224,.225],device='cuda').view(1,3,1,1)
    pixels = np.load(CACHE/'upstream.npy',mmap_mode='r')
    files = {}
    for key,rows in [('recipe',np.array(ids)),('ordered',np.sort(ids))]:
        folder = SAVE/'source'/key
        folder.mkdir(parents=True,exist_ok=True)
        net = fit.initial_model(42)
        fit.train(net,torch.from_numpy(pixels[rows]).cuda(),rows//605,8,.0003,42)
        torch.save(net.state_dict(),folder/'upstream.pt')
        files[key] = digest(folder/'upstream.pt')
    return files


def examples(data,seed):
    seed_all(seed)
    FeatureGate(2).cuda()
    return gate_examples(data),torch.cuda.get_rng_state()


def optimize(x,y,seed,rng):
    seed_all(seed)
    gate = FeatureGate(2).cuda()
    torch.cuda.set_rng_state(rng)
    fit_binary(gate,x,y)
    return gate.eval()


def run():
    configure()
    record = read(SAVE/'manifest.json')
    strict = read(DOCS/'active_fits.json')
    train,_,_ = partition(read(DOCS/'context_edges.json'))
    require(all(digest(CACHE/k)==read(DOCS/'fits.json')['inputs']['pixels'][k]
                for k in ('clean.npy','upstream.npy','boxes.npy')),'Changed source')
    summary = {'code':digest(Path(__file__)),'files':classifiers(),'folds':{},
               'legacy_train_sha':digest(ROOT/'output/demo/training.json'),
               'plan':digest(PAPER/'FOLLOWUP.md')}
    boxes = np.load(CACHE/'boxes.npy')[0]
    visible = boxes.reshape(-1,4).any(1)
    pixels = np.load(CACHE/'clean.npy',mmap_mode='r')
    obs, hashes = features(np.r_[train,TEST].tolist(),boxes)
    require(all(record['features'][k]==v for k,v in hashes.items()),'Changed observations')
    p0 = torch.full((150*605,5),float('nan'),device='cuda')
    for s in train:
        with np.load(ROOT/f'output/map/cache/scenes/{s:03d}.npz') as z:
            p0[(s-1)*605:s*605] = torch.tensor(z['probs'],device='cuda')
    output = {}
    for axis,seed in REPEATS:
        for f in range(3):
            key = f'{axis}{f}_{seed}'
            allowed,held = bands(axis,f)
            rows = ids_for(train,allowed)
            strict_p = predict_rows(OUT/'runs'/key,rows,pixels,visible,strict['identity']['upstream'][key])
            with np.load(OUT/f'active/{key}/walk.npz') as z:
                h = z['history']
                require(np.array_equal(h[:,0],ids_for(TEST,held)),'Incorrect test starts')
                strict_p[h[:,0]] = torch.tensor(z['p'],device='cuda')
            xs,ys,rngs = [],[],[]
            for probs in (p0,strict_p):
                (x,y),rng = examples(Sample(train,obs,probs,[allowed],seed),seed)
                xs.append(x)
                ys.append(y)
                rngs.append(rng)
            require(torch.equal(rngs[0],rngs[1]) and torch.equal(xs[0][:,:135],xs[1][:,:135]) and
                    torch.equal(xs[0][:,140:275],xs[1][:,140:275]),'Unpaired walk or memory')
            gatefile = SAVE/f'cases/{key}.pt'
            exactfile = OUT/f'active/{key}/models.pt'
            require(digest(gatefile)==record['fits'][key]['weights'] and
                    digest(exactfile)==strict['runs'][key]['weights'],'Changed comparison weights')
            old = network(torch.load(gatefile,weights_only=True,map_location='cpu')['buffered'])
            new = network(torch.load(exactfile,weights_only=True,map_location='cpu')['gate'])
            models = {str(i)+str(j):optimize(xs[i],ys[j],seed,rngs[0]) for i in (0,1) for j in (0,1)}
            require(maxdiff(old,models['00'])==maxdiff(new,models['11'])==0,'Control did not reproduce')
            if axis=='x' and seed==42:
                for k,sha in summary['files'].items():
                    p = predict_rows(SAVE/'source'/k,rows,pixels,visible,sha)
                    models[k] = train_gate(Sample(train,obs,p,[allowed],seed),seed)
            output[key] = np.stack([trace(g,obs,strict_p,h) for g in models.values()])
            with np.load(SAVE/f'cases/{key}.npz') as z:
                require(np.array_equal(z['alt'][3],output[key][0]) and
                        np.array_equal(z['ops'][7],output[key][3]),'Endpoint replay mismatch')
            summary['folds'][key] = {'keys':list(models),'rows':len(ys[0]),
                    'different_targets':int((ys[0]!=ys[1]).any(1).sum())}
            print(key,'paired, exact endpoint reproduction',flush=True)
    np.savez_compressed(SAVE/'targets.npz',**output)
    summary['sha256'] = digest(SAVE/'targets.npz')
    write(SAVE/'targets.json',summary)


if __name__=='__main__':
    run()
