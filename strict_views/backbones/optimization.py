"""Preserve the original targets. Diagnose upstream optimization in matched new arms."""
import argparse
from pathlib import Path
import numpy as np

from .vision import torch, nn, F, encoder, classifier, fit, setup
from .common import (CACHE, OUT, PAPER, MODELS, SEEDS, CHECKPOINTS, TEST, GRID, bands, cohort,
                     indices, index_digest, validate_pixels, visible, identity, sha, read, require, write)
from .proposals import runs
from ..reliable_fit import ridge, calibrate

EXTRA = OUT/'optimization'
RECIPES = ('split_lr','linear')


def origin():
    return dict(inputs=identity('optimization','vision','proposals'),plan=sha(PAPER/'OPTIMIZATION.md'),
                original=sha(OUT/'classifiers.json'))


def train_split(net,rgb,labels,seed):
    # Keep the generator and per-step objective aligned with strict_views.fit.train.
    rng = torch.Generator(device='cuda').manual_seed(seed)
    opt = torch.optim.AdamW([dict(params=net[0].parameters(),lr=1.e-5),
                             dict(params=net[1].parameters(),lr=1.e-3)],weight_decay=.0001,fused=True)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=8)
    y = torch.as_tensor(labels,dtype=torch.long,device='cuda')
    net.train()
    losses = []
    for _ in range(8):
        order = torch.randperm(len(labels),generator=rng,device='cuda')
        total = torch.zeros((),device='cuda')
        for ix in order.split(fit.BATCH):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                p = net(fit.minibatch(rgb.index_select(0,ix),rng))
                loss = F.cross_entropy(p,y[ix],label_smoothing=.03)
            loss.backward()
            opt.step()
            total += loss.detach()*len(ix)
        lr.step()
        require(torch.isfinite(total).item(),'Split-rate fit failed')
        losses.append(float(total)/len(labels))
    return losses


@torch.inference_mode()
def fit_linear(net,pixels,ids):
    # Only the allowed X views from the isolated crops are embedded for this head.
    x = torch.cat([F.normalize(net(fit.minibatch(torch.from_numpy(pixels[u]).cuda())),dim=1)
                   for u in np.array_split(ids,(len(ids)+191)//192)])
    y = torch.as_tensor(ids//605,device='cuda')
    raw = np.full((len(ids),5),np.nan)
    inner = []
    for f in range(3):
        train,valid = (b[ids%605] for b in bands('y',f))
        require(np.abs(GRID[ids[train]%605,1,None]-GRID[ids[valid]%605,1]).min()>=20
                and np.isnan(raw[valid]).all(),'Linear calibration buffer')
        w,b,c = ridge(x[train],y[train])
        require(c.tolist()==list(range(5)),'Missing class')
        raw[valid] = (x[valid]@w+b).cpu().numpy()
        inner.append([int(train.sum()),int(valid.sum())])
    require(np.isfinite(raw).all(),'Incomplete linear calibration')
    inverse = calibrate(raw,ids//605)
    w,b,c = ridge(x,y)
    return (w*inverse).cpu().numpy(),(b*inverse).cpu().numpy(),dict(
        inverse_temperature=float(inverse),inner=inner,correct=int((raw.argmax(1)==ids//605).sum()))


def train():
    env = setup()
    cohort()
    validate_pixels('upstream.npy')
    pixels = np.load(CACHE/'upstream.npy',mmap_mode='r')
    EXTRA.mkdir(exist_ok=True,parents=True)
    original = read(OUT/'classifiers.json')
    log = dict(origin=origin(),environment=env,split_lr={},linear={})
    heads = {}
    for name,seed,f,key in runs():
        mask = np.tile(bands('x',f)[0],5)
        ids = np.flatnonzero(mask)
        ref = original['fits'][key]['signature']
        require(ref['rows']==index_digest(mask) and ref['weights']==CHECKPOINTS[name][1],
                'Different seed cohort or weights')
        if seed==SEEDS[0]:
            prefix = f'{name}_x{f}'
            w,b,record = fit_linear(encoder(name,'native'),pixels,ids)
            heads[prefix+'_w'],heads[prefix+'_b'] = w,b
            log['linear'][prefix] = dict(record,rows=ref['rows'],n=len(ids))
        path = EXTRA/(key+'.pt')
        meta = EXTRA/(key+'.json')
        if meta.is_file():
            entry = read(meta)
            require(entry['origin']==log['origin'] and entry['sha256']==sha(path)
                    and entry['rows']==ref['rows'],'Stale split fit')
        else:
            net = classifier(name,seed)
            loss = train_split(net,torch.from_numpy(pixels[ids]).cuda(),ids//605,seed)
            torch.save(net.state_dict(),path)
            del net
            entry = dict(origin=log['origin'],rows=ref['rows'],sha256=sha(path),loss=loss)
            write(meta,entry)
        log['split_lr'][key] = entry
        print(key,round(entry['loss'][-1],5),flush=True)
    np.savez_compressed(EXTRA/'isolated.npz',**heads)
    log['isolated'] = sha(EXTRA/'isolated.npz')
    write(EXTRA/'training.json',log)


@torch.inference_mode()
def predict():
    setup()
    validate_pixels('clean.npy','boxes.npy')
    log = read(EXTRA/'training.json')
    require(log['origin']==origin() and len(log['split_lr'])==36 and len(log['linear'])==12
            and log['isolated']==sha(EXTRA/'isolated.npz'),'Verify all supplemental fits first')
    ids = indices(TEST,np.ones(605,bool))
    valid = visible()[ids]
    pixels = np.load(CACHE/'clean.npy',mmap_mode='r')
    prob = np.full((4,3,len(ids),5),np.nan,np.float32)
    prob[:,:,~valid] = 0
    linear = np.full((4,1,len(ids),5),np.nan,np.float32)
    linear[:,:,~valid] = 0
    with np.load(EXTRA/'isolated.npz') as heads:
        for name,seed,f,key in runs():
            i = MODELS.index(name)
            keep = bands('x',f)[1][ids%605]&valid
            if seed==SEEDS[0]:
                prefix = f'{name}_x{f}'
                w,b = (torch.tensor(heads[prefix+k],device='cuda') for k in ('_w','_b'))
                cache = OUT/'embeddings'/f'{name}_native_test'
                rec = read(cache/'record.json')
                require(rec['files']['features.npy']==sha(cache/'features.npy')
                        and np.array_equal(np.load(cache/'rows.npy'),ids[valid]),'Linear test features')
                x = np.load(cache/'features.npy',mmap_mode='r')[0,keep[valid]]
                linear[i,0,keep] = (torch.tensor(x,device='cuda')@w+b).softmax(1).cpu().numpy()
            path = EXTRA/(key+'.pt')
            require(log['split_lr'][key]['sha256']==sha(path),'Changed split weights')
            net = classifier(name,seed)
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            prob[i,seed-42,keep] = fit.predict(net,pixels,ids[keep])
            del net
            if f==2:
                print(name,seed,'held predictions',flush=True)
    for key,block in zip(RECIPES,(prob,linear)):
        require(np.allclose(block.sum(-1),valid,atol=2e-6),'Invalid supplementary proposals')
        np.savez_compressed(EXTRA/(key+'.npz'),prob=block)
    write(EXTRA/'predictions.json',dict(training=sha(EXTRA/'training.json'),
          **{key:sha(EXTRA/(key+'.npz')) for key in RECIPES}))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--test',action='store_true')
    predict() if p.parse_args().test else train()
