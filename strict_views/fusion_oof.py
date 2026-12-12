"""Stacking inputs from matched background-held-out gates and crop heads. Training only."""
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize
from map_baseline.features import ResNet50

from .active import gate_input, region_graph
from .crossover import Sample, train_gate
from .protocol import (ROOT, LABELS, TEST, bands, read, write, require, digest,
                       index_digest, OUT as STRICT)
from .reliable_fit import (CACHE, WEIGHTS, SAVE, DOC, init, features, fit, ids_for,
                           ridge, classify_region, model, predict50)
from .reliability import cohort, REGIMES, PAPER as PRIOR
from .rq4_fit import degrade
from .rq4 import PAPER as RQ4, LEVELS

OUT = ROOT/'output/adaptive_fusion'
PAPER = ROOT/'docs/adaptive_fusion'
TRAIN_SIZES = (128,32,8)


@torch.inference_mode()
def crops(pixels,ids):
    net = ResNet50()
    net.load_state_dict(torch.load(WEIGHTS,map_location='cpu',weights_only=True))
    net.to('cuda',memory_format=torch.channels_last).eval()
    table = torch.full((3,len(pixels),2048),float('nan'),device='cuda')
    for part in np.array_split(ids,(len(ids)+191)//192):
        rgb = fit.minibatch(torch.from_numpy(pixels[part]).cuda())
        for i,side in enumerate(TRAIN_SIZES):
            table[i,part] = normalize(net(degrade(rgb,side)),dim=1)
    return table


def partitions(mode,f,visible,original,cal):
    omit = REGIMES.index(mode)
    scenes,bg = cohort(omit)
    allowed,held = bands('x',f)
    rows = ids_for(scenes,allowed)
    active = np.zeros_like(visible)
    active[rows] = visible[rows]
    key = f'{mode}_x{f}'
    prev = original['support'][key]
    groups = cal[key]['groups']
    require(prev['row_digest']==index_digest(active) and prev['scenes']==scenes.tolist()
            and not held[rows%605].any() and not np.intersect1d(bg[scenes-1],bg[TEST-1]).size
            and sorted(sum(groups,[]))==np.unique(bg[scenes-1]).tolist()
            and len(groups)==4 and prev['crop']['groups']==groups,'Invalid OOF split')
    result = []
    for group in groups:
        val = np.isin(bg[scenes-1],group)
        train,test = scenes[~val],scenes[val]
        require(set(LABELS[train-1])==set(range(omit,5)) and not
                np.intersect1d(bg[train-1],bg[test-1]).size,'Invalid training class or group')
        result.append((train,test))
    return result


@torch.no_grad()
def held_verifier(crop,visible,split,mode,f,cal):
    omit = REGIMES.index(mode)
    info = cal[f'{mode}_x{f}']
    scores = np.zeros((3,len(visible),5),np.float32)
    correct = np.zeros(3,int)
    for train,valid in split:
        a,b = [ids_for(s,bands('x',f)[0]) for s in (train,valid)]
        a,b = a[visible[a]],b[visible[b]]
        w,c,classes = ridge(crop[0,a],torch.as_tensor(LABELS[a//605],device='cuda'))
        require(classes.tolist()==list(range(omit,5)),'Changed support columns')
        for i in range(3):
            logits = (crop[i,b]@w+c).cpu().numpy()
            correct[i] += (logits.argmax(1)+omit==LABELS[b//605]).sum()
            scores[i,b,omit:] = logits*info['beta'][0]
    require(correct.tolist()==[info['correct'][LEVELS.index(v)] for v in TRAIN_SIZES],
            'Training-only crop control changed')
    return scores


def held_pairs(scenes,allowed,p,omit):
    legal,nxt = region_graph(allowed)
    views,actions = np.nonzero(legal[:,:24])
    base = (scenes[:,None]-1)*605
    a,b = (base+views).ravel(),(base+nxt[views,actions]).ravel()
    vis = p.sum(1)>0
    label = p.argmax(1)
    old,new = label[a],label[b]
    truth = LABELS[a//605]
    mask = vis[a]&vis[b]&(old!=new)&(old>=omit)&(new>=omit)&((old==truth)|(new==truth))
    require((a//605==b//605).all() and allowed[a%605].all() and allowed[b%605].all(),
            'Pair escaped training band')
    return a[mask],b[mask]


def held_gate(obs,prob,split,f,omit,seed):
    allowed = bands('x',f)[0]
    p = prob.cpu().numpy()
    rows,counts = [],[]
    for train,valid in split:
        net = train_gate(Sample(train,obs,prob,[allowed],seed),seed,sorted_scores=True)
        a,b = held_pairs(valid,allowed,p,omit)
        with torch.no_grad():
            x = gate_input(obs[a],prob[a],obs[b],prob[b])
            logits = net(x).cpu().numpy()
        require(np.isfinite(logits).all(),'Nonfinite gate')
        rows.append((a,b,logits[:,0]-logits[:,1]))
        counts.append(len(a))
    a,b,g = [np.concatenate(z) for z in zip(*rows)]
    require(len(g)>0,'No held-out contrasts')
    return dict(a=a.astype(np.int32),b=b.astype(np.int32),gate=g),counts


def run():
    scenes,strict,identity = init()
    OUT.mkdir(exist_ok=True,parents=True)
    boxes = np.load(CACHE/'boxes.npy')[0]
    visible = boxes.reshape(-1,4).any(1)
    pixels = np.load(CACHE/'clean.npy',mmap_mode='r')
    old = read(PRIOR/'fits.json')
    archive = read(DOC/'fits.json')['fits']
    cal = read(RQ4/'manifest.json')['calibration']
    obs,hashes = features(scenes.tolist(),boxes)
    require(hashes==read(SAVE/'train_features.json') and
            digest(SAVE/'train_features.json')==archive['x0_42']['identity']['features'],
            'Changed scene features')
    ids = ids_for(scenes,np.ones(605,bool))
    crop = crops(pixels,ids[visible[ids]])
    log = dict(plan=digest(PAPER/'PLAN.md'),code=digest(Path(__file__)),
               sizes=list(TRAIN_SIZES),torch=str(torch.__version__),folds={},fits={})
    splits = {}
    for omit,mode in enumerate(REGIMES):
        for f in range(3):
            key = f'{mode}_x{f}'
            splits[key] = partitions(mode,f,visible,old,cal)
            v = held_verifier(crop,visible,splits[key],mode,f,cal)
            file = OUT/(key+'.npy')
            np.save(file,v)
            log['folds'][key] = dict(splits=[dict(train=a.tolist(),valid=b.tolist())
                                              for a,b in splits[key]],verifier=digest(file))
    del crop
    print('Cross-fitted crop controls match the archived training counts.',flush=True)
    for f in range(3):
        ids = ids_for(scenes,bands('x',f)[0])
        for seed in (42,43,44):
            key = f'x{f}_{seed}'
            upstream = STRICT/'runs'/key/'upstream.pt'
            file = SAVE/key/'r50.pt'
            entry = archive[key]
            require(entry['identity']['source']==identity and
                    digest(upstream)==strict['identity']['upstream'][key] and
                    digest(file)==entry['files']['r50.pt'],'Wrong source models')
            r18 = torch.full((len(pixels),5),float('nan'),device='cuda')
            r18[ids] = classify_region(upstream,pixels,ids,visible)
            r50 = predict50(model(seed,file),pixels,ids,visible)
            for tag,prob in [('18',r18),('50',r50)]:
                for omit,mode in enumerate(REGIMES):
                    data,counts = held_gate(obs,prob,splits[f'{mode}_x{f}'],f,omit,seed)
                    data['prob'] = prob.cpu().numpy()
                    name = f'{mode}_{tag}_{key}'
                    path = OUT/(name+'.npz')
                    np.savez(path,**data)
                    log['fits'][name] = dict(n=counts,sha256=digest(path))
                    print(name,sum(counts),'OOF pairs',flush=True)
            write(OUT/'oof.json',log)


if __name__=='__main__':
    run()
