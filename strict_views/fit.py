"""Paired fits on the permitted rows of one fold. No model selection."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')

import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import ExtraTreesClassifier
import sklearn

from demo.classifier import ResNet18
from .protocol import (DOCS, GRID, LABELS, OUT, ROOT, TEST, SEEDS, WEIGHTS,
                       PRETRAINED, digest, masks, plan, read, require, write, claim_guard)
from .prepare import CACHE, MODES, pixel_identity

BATCH = 192
HERE = Path(__file__).resolve().parent
RUNS = OUT/'runs'


def code_identity():
    return {p.relative_to(ROOT).as_posix():digest(p) for p in [
        HERE/'protocol.py', HERE/'prepare.py', HERE/'fit.py', ROOT/'demo/classifier.py']}


def configure():
    torch.set_num_threads(4)
    require(torch.cuda.is_available(), 'Use a CUDA PyTorch environment for these fits')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def initial_model(seed):
    torch.manual_seed(seed)
    net=ResNet18(1000)
    net.load_state_dict(torch.load(WEIGHTS,map_location='cpu',weights_only=True))
    net.fc=nn.Linear(512,5)
    return net.to('cuda',memory_format=torch.channels_last)


def minibatch(pixels, rng=None):
    # NHWC storage gives channels-last strides after permuting.
    x=pixels.permute(0,3,1,2).float().div_(255.)
    if rng is not None:
        jitter=torch.rand((2,len(x),1,1,1),device='cuda',generator=rng).mul_(.4).add_(.8)
        center=x.mean((1,2,3),keepdim=True)
        x.sub_(center).mul_(jitter[0]).add_(center).mul_(jitter[1]).clamp_(0,1)
    return (x-MEAN)/STD


def train(net, rgb, labels, epochs, lr, seed):
    rng=torch.Generator(device='cuda').manual_seed(seed)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.0001,fused=True)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    criterion=nn.CrossEntropyLoss(label_smoothing=.03)
    targets=torch.as_tensor(labels,dtype=torch.long,device='cuda')
    require(len(rgb)==len(labels) and set(labels)==set(range(5)), 'Incomplete training sample')
    net.train()
    losses=[]
    for _ in range(epochs):
        order=torch.randperm(len(labels),generator=rng,device='cuda')
        total=torch.zeros((),device='cuda')
        for ix in order.split(BATCH):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=net(minibatch(rgb.index_select(0,ix),rng))
                loss=criterion(pred,targets[ix])
            loss.backward()
            opt.step()
            total+=loss.detach()*len(ix)
        schedule.step()
        require(torch.isfinite(total).item(), 'Training failed')
        losses.append(float(total)/len(labels))
    return losses


@torch.inference_mode()
def predict(net, pixels, indices):
    net.eval()
    output=[]
    for start in range(0,len(indices),BATCH):
        x=torch.from_numpy(pixels[indices[start:start+BATCH]]).cuda()
        output.append(net(minibatch(x)).softmax(1))
    return torch.cat(output).cpu().numpy()


def draw_modes(boxes, train_ids, seed):
    mode=np.random.default_rng(seed+1709).integers(0,3,size=len(train_ids))
    mode[~boxes[mode,train_ids].any(1)]=0
    return mode


def training_pixels(views, ids, mode):
    if np.isscalar(mode):
        return torch.from_numpy(views[mode][ids]).cuda()
    pixels=np.empty((len(ids),128,128,3),dtype=np.uint8)
    for i in range(3):
        choose=mode==i
        pixels[choose]=views[i][ids[choose]]
    return torch.from_numpy(pixels).cuda()


def geometry(boxes, ids, mode):
    return np.column_stack((boxes[mode,ids],GRID[ids%605]))


def fit_geometry(boxes, ids, y, noisy, test_ids, seed):
    scores={}
    for name,mode in [('geometry',0),('aug_geometry',noisy),('xyz',0)]:
        cols=slice(4,None) if name=='xyz' else slice(None)
        x=geometry(boxes,ids,mode)[:,cols]
        forest=ExtraTreesClassifier(n_estimators=64,random_state=seed,n_jobs=6)
        forest.fit(x,y)
        forest.set_params(n_jobs=1)
        scores[name]=np.stack([forest.predict_proba(geometry(boxes,test_ids,i)[:,cols])
                               for i in range(1 if name=='xyz' else 3)]).astype(np.float32)
    return scores


def one_run(folder, design, images, boxes, axis, fold, seed):
    samples=next(item for item in design['folds'] if (item['mode'],item['fold'])==(axis,fold))
    ident={'axis':axis,'fold':fold,'seed':seed,'mask':samples,'code':code_identity(),
           'plan_sha256':digest(OUT/'split.json'),'pixels_manifest_sha256':digest(CACHE/'complete.json'),
           'pretrained':PRETRAINED,'torch':str(torch.__version__),'numpy':np.__version__,
           'sklearn':sklearn.__version__,'device':torch.cuda.get_device_name(),'batch':BATCH}
    manifest=folder/'manifest.json'
    if manifest.exists():
        saved=read(manifest)
        require(saved['identity']==ident, f'Previous fit has a different identity: {folder}')
        require(all(digest(folder/k)==v for k,v in saved['sha256'].items()), 'Saved outputs changed')
        return
    folder.mkdir(parents=True,exist_ok=True)
    tic=time.perf_counter()
    source,fit,score=masks(boxes[0].any(1).reshape(150,605),
                           np.array(design['training_scenes']),axis,fold)
    ids=np.flatnonzero(fit)
    upids=np.flatnonzero(source)
    y=LABELS[ids//605]
    test_ids=np.flatnonzero(np.isin(np.arange(150)+1,TEST)[:,None] & score[None,:])
    noisy=draw_modes(boxes,ids,seed)
    require(not np.intersect1d(ids,test_ids).size,'Train/test overlap')
    require(len(ids)==samples['training_scene_frames'] and len(upids)==samples['training_crops'],
            'Data selection changed')
    history={}
    net=initial_model(seed)
    history['upstream']=train(net,torch.from_numpy(images['upstream'][upids]).cuda(),
                              upids//605,8,.0003,seed)
    torch.save(net.state_dict(),folder/'upstream.pt')
    upstream={k:v.clone() for k,v in net.state_dict().items()}
    pred={}
    if axis!='matched':
        hold=np.flatnonzero(np.tile(score,5))
        pred['upstream_ids']=hold
        pred['upstream']=predict(net,images['upstream'],hold)
    views=[images[m] for m in MODES]
    for name,mode in [('crop',0),('aug_crop',noisy),('frame',3)]:
        net.load_state_dict(upstream)
        pixels=training_pixels(views,ids,mode)
        history[name]=train(net,pixels,y,4,.0001,seed+100)
        del pixels
        torch.save(net.state_dict(),folder/(name+'.pt'))
        test_views=[3] if name=='frame' else range(3)
        pred[name]=np.stack([predict(net,views[i],test_ids) for i in test_views])
    pred.update(fit_geometry(boxes,ids,y,noisy,test_ids,seed))
    require(all(np.isfinite(v).all() for v in pred.values()),'Non-finite predictions')
    np.savez_compressed(folder/'probabilities.npz',ids=test_ids,fit_ids=ids,up_fit_ids=upids,
                        train_noise=noisy,**pred)
    files=['probabilities.npz',*[k+'.pt' for k in history]]
    write(manifest,{'identity':ident,'train_losses':history,
                    'seconds':time.perf_counter()-tic,'sha256':{k:digest(folder/k) for k in files}})
    print(folder.name,'complete', f'{time.perf_counter()-tic:.1f}s',flush=True)


def run(only=None):
    global MEAN, STD
    configure()
    MEAN=torch.tensor([.485,.456,.406],device='cuda').view(1,3,1,1)
    STD=torch.tensor([.229,.224,.225],device='cuda').view(1,3,1,1)
    seal=read(CACHE/'complete.json')
    require(digest(WEIGHTS)==PRETRAINED,'ImageNet initialization changed')
    require(seal['prepare_sha256']==digest(HERE/'prepare.py'),'Pixel preprocessing changed')
    require(seal['pixels']==pixel_identity(),'Pixel cache changed')
    require(seal['split_sha256']==digest(OUT/'split.json'),'Split manifest changed')
    boxes=np.load(CACHE/'boxes.npy').reshape(3,-1,4)
    design=read(OUT/'split.json')
    require(json.loads(json.dumps(plan(boxes[0].any(1).reshape(150,605))))==design,'Not the frozen split')
    images={m:np.load(CACHE/(m+'.npy'),mmap_mode='r') for m in (*MODES,'upstream')}
    runs=[(k,i,s) for k,ss in SEEDS.items() for s in ss for i in range(3)]
    require(only is None or only in {f'{k}{i}_{s}' for k,i,s in runs},'Unknown run')
    for k,i,s in runs:
        name=f'{k}{i}_{s}'
        if only is None or name==only:
            one_run(RUNS/name,design,images,boxes,k,i,s)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only',help='Optional single repeat, e.g. x0_42')
    parser.add_argument('--scope',default='same_asset')
    args=parser.parse_args()
    claim_guard(args.scope)
    run(args.only)
