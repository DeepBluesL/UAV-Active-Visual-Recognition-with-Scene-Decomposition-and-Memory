"""Reuse raw and SAM embeddings before random projection. No new encoder pass."""
from pathlib import Path

from .reliable_fit import fit_support, init, features, CACHE, SAVE, DOC, ids_for
from .reliable_replay import gate_for, OrderedGate, trace, network
from .conflicts import STARTS, reference
from .protocol import ROOT, TEST, read, write, require, digest, bands
from .reliability import REGIMES, OUT, PAPER, cohort, sources

import numpy as np
import torch
from torch.nn.functional import normalize

METHODS = ('visual_only','direct_visual','paired')


def embeddings(scenes, hashes):
    table = torch.full((150,605,4096),float('nan'),device='cuda')
    for scene in scenes:
        for i,tag in enumerate(('map','ibe_map')):
            path = ROOT/f'output/{tag}/cache/scenes/{scene:03d}.npz'
            require(digest(path)==hashes[f'{tag}/{scene}'], 'Wrong embedding cache')
            with np.load(path, allow_pickle=False) as z:
                data = torch.as_tensor(z['features'],device='cuda',dtype=torch.float32)
                data = torch.nn.functional.layer_norm(data,(2048,))
                table[scene-1,:,2048*i:2048*(i+1)] = normalize(data,dim=1)*(.5**.5)
    return table.view(-1,4096)


@torch.inference_mode()
def run():
    scenes,_,_ = init()
    fits = read(OUT/'fits.json')
    require(fits['source']==sources(), 'Changed primary fits')
    hashes = read(SAVE/'train_features.json')
    require(digest(SAVE/'train_features.json')==
            read(DOC/'fits.json')['fits']['x0_42']['identity']['features'],'Wrong training data')
    boxes = np.load(CACHE/'boxes.npy')[0]
    visible = boxes.reshape(-1,4).any(1)
    train = embeddings(scenes,hashes)
    weights = {}
    log = {'code':digest(Path(__file__)),'plan':digest(PAPER/'CACHED.md'),
           'main':digest(OUT/'fits.json'),'methods':list(METHODS),'support':{}}
    for omit,mode in enumerate(REGIMES):
        train_ids,groups = cohort(omit)
        for f in range(3):
            key = f'{mode}_x{f}'
            rows = ids_for(train_ids,bands('x',f)[0])
            rows = rows[visible[rows]]
            require(len(rows)==fits['support'][key]['n'] and torch.isfinite(train[rows]).all(),
                    'Unexpected training inputs')
            weights[key], summary = fit_support(train[rows],rows,groups)
            require(summary['groups']==fits['support'][key]['crop']['groups'],'Calibration mismatch')
            log['support'][key] = summary
            print(key,'support fitted',flush=True)
    del train
    obs,test_hashes = features(TEST.tolist(),boxes)
    require(test_hashes==read(SAVE/'test_features.json') and
            digest(SAVE/'test_features.json')==read(DOC/'fits.json')['test_features'],'Wrong evaluation data')
    test = embeddings(TEST,test_hashes)
    h,scores,_ = reference()
    decisions = np.full((2,3,2,len(METHODS),3,3,len(STARTS),5),-2,np.int8)
    support = []
    for omit,mode in enumerate(REGIMES):
        available = torch.arange(5,device='cuda')>=omit
        table = torch.zeros((len(visible),5),device='cuda')
        for f in range(3):
            mask = bands('x',f)[1][STARTS%605]
            ids = STARTS[mask]
            rows = ids[visible[ids]]
            params = weights[f'{mode}_x{f}']
            require(params['classes'].tolist()==list(range(omit,5)), 'Bad verifier columns')
            table[rows,omit:] = test[rows]@params['coef'].cuda()+params['bias'].cuda()
            # Same layout as the paired crop gate. The projected control is unused.
            full = torch.cat((obs,table,torch.zeros_like(table)),1)
            for s in range(3):
                key = f'x{f}_{42+s}'
                require(digest(OUT/(key+'.pt'))==fits['fits'][key]['sha256'],'Gate identity mismatch')
                states = torch.load(OUT/(key+'.pt'),map_location='cpu',weights_only=True)
                for j,tag in enumerate(('50','18')):
                    name = mode+'_'+tag
                    direct = network(states[name][0])
                    ranked = OrderedGate(states[name][1],False).cuda().eval()
                    gates = [gate_for(m,direct,ranked,None,available) for m in METHODS]
                    for t in range(3):
                        p = torch.full((150*605,5),float('nan'),device='cuda')
                        p[ids] = torch.as_tensor(scores[j][t,mask],device='cuda')
                        for k,history in enumerate(h):
                            out = np.stack([trace(g,full,p,history[t,mask]) for g in gates])
                            decisions[omit,k,j,:,s,t][:,mask] = out
        support.append(table[STARTS].cpu().numpy())
    require(np.isin(decisions,[-1,0,1]).all(),'Missing decisions')
    file = OUT/'cached.npz'
    np.savez_compressed(file,ops=decisions,support=np.stack(support))
    write(OUT/'cached.json',dict(log,sha256=digest(file)))


if __name__=='__main__':
    run()
