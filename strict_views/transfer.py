"""Three-seed buffered classifier transfer on pre-existing 40 m paths."""
from pathlib import Path
import argparse
import json

from . import fit
from .active import ENCODER, features, classify_region
from .prepare import CACHE
from .crossover import Sample, trace, network, maxdiff
from .gate_targets import examples, optimize
from .protocol import (DOCS, ROOT, OUT, TEST, GRID, bands, read, write, require, digest,
                       partition, index_digest)
from .shadow import ids_for
from .transfer_metrics import SAVE, DOC, TASKS, sweep, GATES
from map_baseline.features import ResNet50, WEIGHT_NAME
from demo.classifier import MEAN, STD
import numpy as np
import torch
from torch import nn

WEIGHTS = ROOT/'output/map/cache/weights'/WEIGHT_NAME


class Crop50(ResNet50):
    """The repository encoder normally returns pooled features. Apply its FC head."""
    def forward(self, x):
        return self.fc(super().forward(x))


def model(seed, path=None):
    torch.manual_seed(seed)
    net = Crop50()
    if path is None:
        net.load_state_dict(torch.load(WEIGHTS,map_location='cpu',weights_only=True))
    net.fc = nn.Linear(2048,5)
    if path is not None:
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net.to('cuda',memory_format=torch.channels_last)


def predict50(net,pixels,ids,visible):
    use = ids[visible[ids]]
    table = torch.full((150*605,5),float('nan'),device='cuda')
    table[ids] = 0
    table[use] = torch.as_tensor(fit.predict(net,pixels,use),device='cuda')
    require(torch.isfinite(table[ids]).all(),'Invalid ResNet50 score')
    return table


def paired_gates(scenes,obs,allowed,probs,seed):
    packs = [examples(Sample(scenes,obs,p,[allowed],seed),seed) for p in probs]
    ((a,ya),ra),((b,yb),rb) = packs
    require(torch.equal(ra,rb) and torch.equal(a[:,:135],b[:,:135])
            and torch.equal(a[:,140:275],b[:,140:275]) and torch.isfinite(a).all()
            and torch.isfinite(b).all(),'Unpaired walk or disallowed observation')
    nets = [optimize(x,y,seed,ra) for x in (a,b) for y in (ya,yb)]
    return nets, int((ya!=yb).any(1).sum()),len(ya)


def init():
    fit.configure()
    fit.MEAN,fit.STD = (torch.as_tensor(x,device='cuda').unsqueeze(0) for x in (MEAN,STD))
    ref = read(DOCS/'active_fits.json')
    require(digest(DOCS/'walks.npz')==ref['packet_sha256'] and
            all(digest(ROOT/k)==v for k,v in ref['identity']['code'].items()),'Changed reference')
    require(digest(WEIGHTS)==ENCODER,'ImageNet ResNet50 changed')
    seal = read(DOCS/'fits.json')['inputs']
    require(all(digest(CACHE/k)==seal['pixels'][k] for k in ('boxes.npy','clean.npy','upstream.npy')),
            'Pixel cache mismatch')
    train,_,groups = partition(read(DOCS/'context_edges.json'))
    require(train.tolist()==ref['identity']['training'] and not set(groups[train-1])&set(groups[TEST-1]),
            'Training scenes or components overlap')
    files = ['strict_views/'+k+'.py' for k in ('transfer','transfer_metrics','gate_targets','crossover','shadow')]
    files += ['map_baseline/features.py','docs/gate_transfer/PLAN.md','docs/strict_views/active_fits.json',
              'docs/strict_views/context_edges.json','docs/strict_views/split.json']
    info = {'code':{name:digest(ROOT/name) for name in files},'weights':ENCODER,
            'torch':str(torch.__version__),'numpy':np.__version__,'gpu':torch.cuda.get_device_name(),
            'gates':list(GATES),'reference':ref['packet_sha256'],'training':train.tolist()}
    return train,ref,info


def train_all(scenes,ref,info,boxes,pixels,visible):
    obs,hashes = features(scenes.tolist(),boxes)
    source = np.load(CACHE/'upstream.npy',mmap_mode='r')
    write(SAVE/'train_features.json',hashes)
    split = read(DOCS/'split.json')
    logs = {}
    for seed,f in TASKS:
        name = f'x{f}_{seed}'
        folder = SAVE/name
        folder.mkdir(exist_ok=True)
        base = OUT/'runs'/name
        original = OUT/'active'/name/'models.pt'
        require(digest(original)==ref['runs'][name]['weights'] and
                digest(base/'upstream.pt')==ref['identity']['upstream'][name],'Changed R18 input')
        allowed,held = bands('x',f)
        mask = np.tile(allowed,5)
        ids = np.flatnonzero(mask)
        expected, = [r for r in split['folds'] if r['mode']=='x' and r['fold']==f]
        with np.load(base/'probabilities.npz') as z:
            require(np.array_equal(ids,z['up_fit_ids']) and index_digest(mask)==expected['upstream_ids_sha256']
                    and np.abs(GRID[allowed,0,None]-GRID[held,0]).min()>=20,'Upstream mismatch')
        rows = ids_for(scenes,allowed)
        ident = {'name':name,'source':info,'features':digest(SAVE/'train_features.json'),
                 'upstream_ids':index_digest(mask),'n_images':len(ids),'gate_views':len(rows)}
        log = folder/'run.json'
        if log.exists():
            rec = read(log)
            require(rec['identity']==ident and all(digest(folder/k)==v for k,v in rec['files'].items()),
                    'Changed fit identity or weights')
        else:
            net = model(seed)
            loss = fit.train(net,torch.from_numpy(source[ids]).cuda(),ids//605,8,.0003,seed)
            torch.save(net.state_dict(),folder/'r50.pt')
            p18 = torch.full((150*605,5),float('nan'),device='cuda')
            p18[rows] = classify_region(base/'upstream.pt',pixels,rows,visible)
            p50 = predict50(net,pixels,rows,visible)
            gates,changed,n = paired_gates(scenes,obs,allowed,(p18,p50),seed)
            prior = network(torch.load(original,map_location='cpu',weights_only=True)['gate'])
            err = maxdiff(gates[0],prior)
            require(err==0,'R18 training control failed')
            torch.save([g.state_dict() for g in gates],folder/'gates.pt')
            rec = {'identity':ident,'loss':loss,'max_weight_error':err,
                   'targets_changed':changed,'target_rows':n,
                   'files':{k:digest(folder/k) for k in ('gates.pt','r50.pt')}}
            write(log,rec)
        logs[name] = rec
        print(name,'trained and checked',flush=True)
    return logs


def run():
    SAVE.mkdir(exist_ok=True,parents=True)
    scenes,ref,info = init()
    boxes = np.load(CACHE/'boxes.npy')[0]
    visible = boxes.reshape(-1,4).any(1)
    pixels = np.load(CACHE/'clean.npy',mmap_mode='r')
    logs = train_all(scenes,ref,info,boxes,pixels,visible)
    obs,hashes = features(TEST.tolist(),boxes)
    write(SAVE/'test_features.json',hashes)
    with np.load(DOCS/'walks.npz') as z:
        paths,probs,actions = z['history'],z['p'],z['choices']
        require(z['runs'].tolist()[:3]==['x_42','x_43','x_44'] and
                np.array_equal(z['scenes'],TEST),'Reference ordering changed')
    packet = {}
    for seed,f in TASKS:
        name = f'x{f}_{seed}'
        folder = SAVE/name
        held = bands('x',f)[1]
        ids = ids_for(TEST,held)
        use = np.tile(held,len(TEST))
        h = paths[seed-42,use]
        require(np.array_equal(h[:,0],ids) and np.all((h<0)|held[h%605]),'Unexpected path')
        p18 = torch.full((150*605,5),float('nan'),device='cuda')
        p18[ids] = torch.as_tensor(probs[seed-42,use],device='cuda')
        p50 = predict50(model(seed,folder/'r50.pt'),pixels,ids,visible)
        gates = [network(g) for g in torch.load(folder/'gates.pt',map_location='cpu',weights_only=True)]
        ops = np.stack([[[trace(g,obs,p,path) for g in gates] for p in (p18,p50)]
                        for path in (h,sweep(ids))])
        require(np.array_equal(ops[0,0,0],actions[seed-42,use]),'R18 path control failed')
        packet[name+'_ops'] = ops
        packet[name+'_p50'] = p50[ids].cpu().numpy()
        packet[name+'_ids'] = ids
        print(name,'paired predictions verified',flush=True)
    path = SAVE/'decisions.npz'
    np.savez_compressed(path,**packet)
    write(SAVE/'fits.json',{'fits':logs,'sha256':digest(path),'test_features':digest(SAVE/'test_features.json'),
                            'all_control_actions_equal':True})


if __name__=='__main__':
    run()
