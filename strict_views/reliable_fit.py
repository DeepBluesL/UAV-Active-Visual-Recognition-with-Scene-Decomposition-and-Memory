"""Fit visual class support and source-only gate controls, before loading test features."""
from .transfer import init, model, predict50, WEIGHTS, fit
from .transfer_metrics import DOC, SAVE, TASKS
from .active import features, classify_region, CACHE
from .crossover import Sample
from .gate_targets import examples, optimize
from .conflict_fit import reorder, identity
from .conflicts import NAMES, OUT as PREV_OUT
from .protocol import (OUT as STRICT, read, write, require, digest, bands, index_digest,
                       LABELS, GRID)
from .reliability import OUT, PREVIOUS, REGIMES, cohort, sources, precision_prior
from .shadow import ids_for
from map_baseline.features import ResNet50
from sklearn.model_selection import GroupKFold

import numpy as np
import torch
from torch.nn.functional import normalize


@torch.inference_mode()
def crop_embeddings(pixels, rows):
    net = ResNet50()
    net.load_state_dict(torch.load(WEIGHTS, map_location='cpu', weights_only=True))
    net.to('cuda', memory_format=torch.channels_last).eval()
    result = torch.full((len(pixels),2048), float('nan'), device='cuda')
    for part in np.array_split(rows, (len(rows)+191)//192):
        rgb = torch.from_numpy(pixels[part]).cuda()
        result[part] = normalize(net(fit.minibatch(rgb)), dim=1)
    require(torch.isfinite(result[rows]).all(), 'Nonfinite support input')
    return result


def ridge(x, y):
    """Centered ridge with mean sample weight one, equal mass per represented class."""
    classes, index, counts = torch.unique(y, sorted=True, return_inverse=True, return_counts=True)
    q = torch.nn.functional.one_hot(index, len(classes)).float()
    w = (len(x)/len(classes)/counts[index].float())[:,None]
    mx, my = (w*x).mean(0), (w*q).mean(0)
    z = x-mx
    matrix = z.T @ (w*z)
    matrix.diagonal().add_(1.)
    coef = torch.linalg.solve(matrix, z.T @ (w*(q-my)))
    return coef, my-mx@coef, classes


def calibrate(raw, truth):
    """Convex multiclass NLL in inverse temperature, with no per-class bias."""
    chosen = raw[np.arange(len(raw)), truth]
    low, high = .01, 100.
    centered = raw-raw.max(1, keepdims=True)
    for _ in range(32):
        beta = (low+high)/2
        prob = np.exp(beta*centered)
        pred = (prob*raw).sum(1)/prob.sum(1)
        if (pred-chosen).mean() < 0:
            low = beta
        else:
            high = beta
    return (low+high)/2


def fit_support(x, rows, bg):
    y = LABELS[rows//605]
    groups = bg[rows//605]
    classes, target = np.unique(y, return_inverse=True)
    y_gpu = torch.as_tensor(y, device=x.device)
    raw = np.full((len(y), len(classes)), np.nan)
    held_groups = []
    for train, valid in GroupKFold(4).split(rows, y, groups):
        require(not set(groups[train]) & set(groups[valid]), 'Inner background overlap')
        coef, intercept, present = ridge(x[train], y_gpu[train])
        require(np.array_equal(present.cpu().numpy(), classes), 'Missing support class')
        raw[valid] = (x[valid]@coef+intercept).cpu().numpy()
        held_groups.append(np.unique(groups[valid]).tolist())
    require(np.isfinite(raw).all(), 'Uncovered calibration rows')
    beta = calibrate(raw, target)
    coef, intercept, present = ridge(x, y_gpu)
    state = {'coef':coef.cpu()*beta, 'bias':intercept.cpu()*beta, 'classes':present.cpu()}
    return state, {'inverse_temperature':beta,'groups':held_groups,'classes':classes.tolist(),
                   'oof_correct':int((raw.argmax(1)==target).sum())}


def train():
    scenes, ref, info = init()
    OUT.mkdir(parents=True, exist_ok=True)
    prior = read(PREVIOUS/'training.json')
    require(prior['source']==identity() and prior['gates']==list(NAMES), 'Old training changed')
    archive = read(DOC/'fits.json')['fits']
    boxes = np.load(CACHE/'boxes.npy')[0]
    visible = boxes.reshape(-1,4).any(1)
    pixels = np.load(CACHE/'clean.npy', mmap_mode='r')
    obs, hashes = features(scenes.tolist(),boxes)
    require(hashes==read(SAVE/'train_features.json'), 'Changed scene features')
    rows = ids_for(scenes, np.ones(605,bool))
    crop = crop_embeddings(pixels, rows[visible[rows]])
    log = {'source':sources(),'torch':str(torch.__version__),'fits':{},'support':{}}
    for omit, mode in enumerate(REGIMES):
        train_scenes, bg = cohort(omit)
        for f in range(3):
            allowed, held = bands('x',f)
            ids = ids_for(train_scenes, allowed)
            mask = np.zeros(len(pixels),bool)
            mask[ids] = visible[ids]
            rows = np.flatnonzero(mask)
            require(np.abs(GRID[allowed,0,None]-GRID[held,0]).min()>=20 and
                    not held[rows%605].any(), 'Bad support split')
            key = f'{mode}_x{f}'
            entry = {'scenes':train_scenes.tolist(),'n':len(rows),'row_digest':index_digest(mask)}
            states = {}
            for name, x in [('crop',crop[rows]), ('projected',normalize(obs[rows,:128],dim=1))]:
                states[name], entry[name] = fit_support(x, rows, bg)
            torch.save(states, OUT/(key+'.pt'))
            entry['sha256'] = digest(OUT/(key+'.pt'))
            log['support'][key] = entry
            print(key,len(rows),'verified support',flush=True)
    for seed, f in TASKS:
        key = f'x{f}_{seed}'
        entry = archive[key]
        folder = SAVE/key
        upstream = STRICT/'runs'/key/'upstream.pt'
        original = PREV_OUT/key/'gates.pt'
        require(entry['identity']['source']==info and digest(upstream)==ref['identity']['upstream'][key]
                and digest(folder/'r50.pt')==entry['files']['r50.pt']
                and digest(original)==prior['fits'][key]['sha256']
                and digest(SAVE/'train_features.json')==entry['identity']['features'], 'Reference changed')
        states = torch.load(original,map_location='cpu',weights_only=True)
        allowed = bands('x',f)[0]
        rows = ids_for(scenes,allowed)
        p18 = torch.full((150*605,5),float('nan'),device='cuda')
        p18[rows] = classify_region(upstream,pixels,rows,visible)
        p50 = predict50(model(seed,folder/'r50.pt'),pixels,rows,visible)
        result = {}
        for omit, mode in enumerate(REGIMES):
            train_scenes,_ = cohort(omit)
            subset = ids_for(train_scenes,allowed)
            valid = subset[visible[subset]]
            for tag,p in [('18',p18),('50',p50)]:
                name = mode+'_'+tag
                pred = p[valid].argmax(1).cpu().numpy()
                confusion = np.bincount(5*LABELS[valid//605]+pred,minlength=25).reshape(5,5)
                item = {'confusion':confusion.tolist(), 'prior':precision_prior(confusion).tolist()}
                if omit:
                    (x,y),rng = examples(Sample(train_scenes,obs,p,[allowed],seed),seed)
                    require(torch.isfinite(x).all(), 'Training history escaped allowed rows')
                    networks = [optimize(z,y,seed,rng) for z in (x,reorder(x,False))]
                    result[name] = [net.cpu().state_dict() for net in networks]
                else:
                    result[name] = [states[NAMES.index(n)] for n in (tag+'_'+tag,'sort'+tag)]
                log['fits'].setdefault(key,{})[name] = item
        torch.save(result,OUT/(key+'.pt'))
        log['fits'][key]['sha256'] = digest(OUT/(key+'.pt'))
        print(key,'source gates ready',flush=True)
    write(OUT/'fits.json',log)


if __name__ == '__main__':
    train()
