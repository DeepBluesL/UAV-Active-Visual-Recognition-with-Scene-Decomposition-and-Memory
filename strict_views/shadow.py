"""Auxiliary train_605 classifiers fitted strictly inside each outer training region."""
from . import fit
from .active import REPEATS, classify_region
from .protocol import (ROOT, DOCS, OUT, GRID, WEIGHTS, PRETRAINED, bands, digest,
                       read, write, partition, require)
from .prepare import CACHE
import numpy as np
import torch
from pathlib import Path

SAVE = ROOT/'output/gate_shift'
PAPER = ROOT/'docs/gate_shift'


def blocks(axis, fold):
    allowed, held = bands(axis,fold)
    points = GRID[:,0 if axis=='x' else 1]
    x = np.unique(points[allowed])
    n = (len(x)-1)//2
    a,b = (np.isin(points, part) for part in (x[:n], x[-n:]))
    require(not ((a|b)&~allowed).any() and points[b].min()-points[a].max()>=20
            and not ((a|b)&held).any() and a.sum()==b.sum()>=64, 'Invalid inner split')
    return a,b


def ids_for(scenes, mask):
    return ((np.asarray(scenes)[:,None]-1)*605+np.flatnonzero(mask)).ravel()


def run():
    fit.configure()
    fit.MEAN = torch.tensor([.485,.456,.406],device='cuda').view(1,3,1,1)
    fit.STD = torch.tensor([.229,.224,.225],device='cuda').view(1,3,1,1)
    train, _, _ = partition(read(DOCS/'context_edges.json'))
    seal = read(DOCS/'fits.json')['inputs']
    require(digest(WEIGHTS)==PRETRAINED and
            all(digest(CACHE/k)==seal['pixels'][k] for k in ('upstream.npy','clean.npy','boxes.npy')),
            'Changed image inputs')
    up = np.load(CACHE/'upstream.npy',mmap_mode='r')
    clean = np.load(CACHE/'clean.npy',mmap_mode='r')
    visible = np.load(CACHE/'boxes.npy')[0].reshape(-1,4).any(1)
    for axis,seed in REPEATS:
        for fold in range(3):
            parts = blocks(axis,fold)
            name = f'{axis}{fold}_{seed}'
            folder = SAVE/'shadow'/name
            folder.mkdir(exist_ok=True,parents=True)
            manifest = folder/'fit.json'
            identity = {'recipe':fit.code_identity(),'script':digest(Path(__file__)),
                        'plan':digest(PAPER/'PLAN.md'),'name':name,'train':train.tolist(),
                        'cols':[np.unique(GRID[m,0 if axis=='x' else 1]).tolist() for m in parts],
                        'seal':digest(DOCS/'fits.json')}
            if manifest.exists():
                saved = read(manifest)
                require(saved['identity']==identity and all(digest(folder/k)==v for k,v in
                        saved['files'].items()),'Auxiliary fit identity changed')
                continue
            ids = ids_for(train,parts[0]|parts[1])
            p,loss,source = [],[],[]
            for j,m in enumerate(parts):
                use = np.flatnonzero(np.tile(m,5))
                source.append(use)
                net = fit.initial_model(seed)
                loss.append(fit.train(net,torch.from_numpy(up[use]).cuda(),use//605,8,.0003,seed))
                path = folder/f'{j}.pt'
                torch.save(net.state_dict(),path)
                p.append(classify_region(path,clean,ids,visible).cpu().numpy())
            np.savez_compressed(folder/'probs.npz',ids=ids,p=np.stack(p),source=np.stack(source))
            files = {k:digest(folder/k) for k in ('0.pt','1.pt','probs.npz')}
            write(manifest,{'identity':identity,'loss':loss,'files':files})
            print(name, 'inner columns',identity['cols'],flush=True)


if __name__=='__main__':
    run()
