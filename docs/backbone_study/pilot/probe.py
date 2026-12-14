"""Frozen backbone screening on the 82 permitted training scenes only.
From the project root run python -m output.backbone_pilot.probe
"""
import hashlib
import time
from pathlib import Path
import numpy as np
import torch
import torchvision
from torchvision import models
from torch import nn
from strict_views.protocol import (ROOT, DOCS, LABELS, GRID, TEST, partition,
                                   require, bands, read, write)
from strict_views.reliable_fit import CACHE, fit, ridge, WEIGHTS
from strict_views.rq4_fit import degrade
from strict_views.active import region_graph
from demo.classifier import MEAN, STD

HERE = Path(__file__).resolve().parent
NAMES = ('resnet50','convnext_tiny','swin_t','mobilenet_v3_small')
FILES = [WEIGHTS, HERE/'weights/convnext_tiny-983f1562.pth', HERE/'weights/swin_t-704ceda3.pth',
         Path(torch.hub.get_dir())/'checkpoints/mobilenet_v3_small-047dcff4.pth']


def sha(path):
    state = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda:stream.read(4*1024*1024),b''):
            state.update(data)
    return state.hexdigest()


def encoder(name,path):
    fingerprint = sha(path)
    require(fingerprint.startswith(path.stem.split('-')[-1]),'Bad weight hash')
    net = getattr(models,name)(weights=None)
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    if name=='resnet50':
        net.fc = nn.Identity()
    elif name=='swin_t':
        net.head = nn.Identity()
    elif name=='convnext_tiny':
        net.classifier[-1] = nn.Identity()
    else:
        net.classifier = nn.Identity()
    return net.to('cuda',memory_format=torch.channels_last).eval(),fingerprint


def splits(scenes,group,rows):
    out = []
    counts = np.zeros(len(rows),int)
    folds = read(ROOT/'docs/adaptive_fusion/fits.json')['oof']['folds']
    for f in range(3):
        allowed,held = bands('x',f)
        require(abs(GRID[allowed,0,None]-GRID[held,0]).min()>=20,'X overlap')
        for split in folds[f'all_train_x{f}']['splits']:
            a,b = [np.asarray(split[k])-1 for k in ('train','valid')]
            require(np.array_equal(np.sort(np.r_[a,b]),scenes-1) and
                    not np.intersect1d(group[a],group[b]).size,'Background overlap')
            train = np.flatnonzero(np.isin(rows//605,a)&allowed[rows%605])
            valid = np.flatnonzero(np.isin(rows//605,b)&held[rows%605])
            counts[valid] += 1
            out.append((train,valid))
    require((counts==1).all(),'Missing or duplicate held views')
    return out


@torch.inference_mode()
def run():
    fit.configure()
    fit.MEAN,fit.STD = [torch.as_tensor(x,device='cuda').unsqueeze(0) for x in (MEAN,STD)]
    fingerprints = read(DOCS/'fits.json')['inputs']['pixels']
    for key in ('boxes.npy','clean.npy'):
        require(sha(CACHE/key)==fingerprints[key],'Changed pixels')
    scenes,_,group = partition(read(DOCS/'context_edges.json'))
    require(len(scenes)==82 and not np.intersect1d(group[scenes-1],group[TEST-1]).size,
            'Test background used')
    visible = np.load(CACHE/'boxes.npy',mmap_mode='r')[0].reshape(-1,4).any(1)
    pixels = np.load(CACHE/'clean.npy',mmap_mode='r')
    ids = ((scenes[:,None]-1)*605+np.arange(605)).ravel()
    rows = ids[visible[ids]]
    tasks = splits(scenes,group,rows)
    label = torch.as_tensor(LABELS[rows//605],device='cuda')
    print(len(scenes),'scenes',len(rows),'views',len(tasks),'fits per network',flush=True)
    for name,file in zip(NAMES,FILES):
        net,fingerprint = encoder(name,file)
        start = time.perf_counter()
        feats = None
        for ix in np.array_split(np.arange(len(rows)),(len(rows)+191)//192):
            clean = fit.minibatch(torch.from_numpy(pixels[rows[ix]]).cuda())
            for t,kind in enumerate((128,'center','corners')):
                y = nn.functional.normalize(net(degrade(clean,kind)),dim=1)
                if feats is None:
                    feats = torch.empty((3,len(rows),y.shape[1]),device='cuda')
                feats[t,ix] = y
        require(torch.isfinite(feats).all(),'Invalid embedding')
        logits = np.full((3,len(rows),5),np.nan,np.float32)
        for train,valid in tasks:
            w,b,classes = ridge(feats[0,train],label[train])
            require(classes.tolist()==list(range(5)),'Missing training class')
            logits[:,valid] = (feats[:,valid]@w+b).cpu().numpy()
        require(np.isfinite(logits).all(),'Bad score')
        target = HERE/(name+'.npz')
        np.savez_compressed(target,rows=rows,logits=logits)
        seconds = time.perf_counter()-start
        write(HERE/(name+'.json'),dict(weights=file.name,sha256=fingerprint,
              torch=str(torch.__version__),torchvision=str(torchvision.__version__),
              features=int(feats.shape[-1]),output=sha(target),runtime=seconds,
              code=sha(Path(__file__)),plan=sha(HERE/'PLAN.md'),
              folds=sha(ROOT/'docs/adaptive_fusion/fits.json')))
        print(name,feats.shape[-1],round(seconds,1),'seconds',flush=True)
        del net,feats


if __name__=='__main__':
    run()
