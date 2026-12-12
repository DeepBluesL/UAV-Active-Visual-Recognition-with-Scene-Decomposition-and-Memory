"""Post hoc replication of the strict Y active experiment with two extra seeds."""
from . import fit
from .active import (CACHE, Region, features, train_models, configure, rollout,
                     BUDGET, COST, FeatureGate, FeatureGain)
from .protocol import (ROOT, OUT, DOCS, TEST, WEIGHTS, PRETRAINED, read, partition,
                       require, digest, write, bands)
from .shadow import SAVE, PAPER, ids_for
from pathlib import Path
import hashlib
import numpy as np
import torch


def run():
    configure()
    source = read(DOCS/'active_fits.json')
    require(all(digest(ROOT/file)==sha for file,sha in source['identity']['code'].items()),
            'Active program changed')
    require(digest(WEIGHTS)==PRETRAINED and all(digest(CACHE/k)==v for k,v in
            read(DOCS/'fits.json')['inputs']['pixels'].items() if k in ('upstream.npy','clean.npy','boxes.npy')),
            'Source mismatch')
    fit.MEAN = torch.tensor([.485,.456,.406],device='cuda').view(1,3,1,1)
    fit.STD = torch.tensor([.229,.224,.225],device='cuda').view(1,3,1,1)
    train,_,_ = partition(read(DOCS/'context_edges.json'))
    boxes = np.load(CACHE/'boxes.npy')[0]
    up = np.load(CACHE/'upstream.npy',mmap_mode='r')
    pixels = np.load(CACHE/'clean.npy',mmap_mode='r')
    visible = boxes.reshape(-1,4).any(1)
    log = {'code':digest(Path(__file__)),'plan':digest(PAPER/'AXIS.md'),
           'active':digest(DOCS/'active_fits.json'),'training':train.tolist(),'folds':{}}
    jobs = [(seed,f) for seed in (42,43,44) for f in range(3)]
    obs, hashes = features(train.tolist(),boxes)
    previous = read(SAVE/'manifest.json')['features']
    require(all(previous[k]==v for k,v in hashes.items()),'Source features changed')
    for seed,f in jobs:
        key = f'y{f}_{seed}'
        path = SAVE/'replication'/key
        path.mkdir(exist_ok=True,parents=True)
        allowed,held = bands('y',f)
        ids = np.flatnonzero(np.tile(allowed,5))
        require(not allowed[held].any() and not set(train)&set(TEST),'Data overlap')
        net = fit.initial_model(seed)
        fit.train(net,torch.from_numpy(up[ids]).cuda(),ids//605,8,.0003,seed)
        torch.save(net.state_dict(),path/'upstream.pt')
        data = Region(train.tolist(),allowed,obs,pixels,visible,path/'upstream.pt',True)
        models,_ = train_models(data,seed)
        torch.save({k:m.state_dict() for k,m in models.items()},path/'models.pt')
        log['folds'][key] = {'weights':digest(path/'models.pt'),'classifier':digest(path/'upstream.pt'),
                             'train_605_ids_sha256':hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest(),
                             'upstream_count':len(ids)}
        if seed==42:
            expected = torch.load(OUT/f'active/{key}/models.pt',map_location='cpu',weights_only=True)
            for k,m in models.items():
                require(all(torch.equal(v.cpu(),expected[k][w]) for w,v in m.state_dict().items()),
                        'Positive-control weights changed')
        print(key,'trained',flush=True)
    del obs
    obs, hashes = features(TEST.tolist(),boxes)
    require(all(previous[k]==v for k,v in hashes.items()),'Test feature mismatch')
    packet = {}
    for seed,f in jobs:
        key = f'y{f}_{seed}'
        path = SAVE/'replication'/key
        held = bands('y',f)[1]
        test = Region(TEST.tolist(),held,obs,pixels,visible,path/'upstream.pt',False)
        models = {'gate':FeatureGate(2).cuda(),'gain_final':FeatureGain().cuda()}
        weights = torch.load(path/'models.pt',map_location='cuda',weights_only=True)
        for k,m in models.items():
            m.load_state_dict(weights[k])
            m.eval()
        first = rollout(test,TEST.tolist(),models,'gain_final',BUDGET,COST,seed)
        test.labels.fill_(555)
        second = rollout(test,TEST.tolist(),models,'gain_final',BUDGET,COST,seed)
        require(all(np.array_equal(first[k],second[k]) for k in first if k!='labels'),'Label use')
        ids = ids_for(TEST,held)
        p = test.p[ids].cpu().numpy()
        arrays = {'history':first['history'].astype('int32'),'choices':first['gate_choices'].astype('int8'),
                  'distance':first['distance_m'].astype('uint8'),'direct':first['predictions'].astype('int8'),
                  'p':p}
        require(np.array_equal(ids,arrays['history'][:,0]),'Unexpected held views')
        if seed==42:
            with np.load(OUT/f'active/{key}/walk.npz') as z:
                require(all(np.array_equal(v,z[k]) for k,v in arrays.items()),'Control mismatch')
        else:
            packet.update({key+'_'+k:v for k,v in arrays.items()})
    np.savez_compressed(SAVE/'axis.npz',**packet)
    log['packet'] = digest(SAVE/'axis.npz')
    log['y42_reproduced'] = True
    write(SAVE/'axis.json',log)
    print('Y seed 42 reproduced exactly. Added 43 and 44.')


if __name__=='__main__':
    run()
