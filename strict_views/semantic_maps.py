"""Extract class activation residuals from the original pooled crop verifier."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .protocol import LABELS, ROOT, TEST, bands, digest, read, write, require
from .rq4 import REGIMES, LEVELS, STARTS, PAPER as RQ4
from .rq4_fit import degrade, weights, PRIOR, CACHE, init, ids_for, WEIGHTS, fit, ResNet50
from .fusion_fit import audit, identity
from .fusion_oof import TRAIN_SIZES, PAPER as BASE, crops
from .fusion_quality import sharpness
from .fusion_nested import load_nested
from .reliable_fit import ridge

OUT = ROOT/'output/semantic_evidence'
PAPER = ROOT/'docs/semantic_evidence'
CONDITIONS = LEVELS+('top','bottom','left','right')


def transform(x,tag):
    if tag in LEVELS:
        return degrade(x,tag)
    require(tag in CONDITIONS,'Unknown condition')
    y = x.clone()
    if tag=='top':
        y[:,:,:32,:] = 0
    if tag=='bottom':
        y[:,:,-32:,:] = 0
    if tag=='left':
        y[:,:,:,:32] = 0
    if tag=='right':
        y[:,:,:,-32:] = 0
    return y


def spatial_maps(layer,pooled,coef):
    """Cell contributions excluding intercept. Their mean is the linear part."""
    cells = layer.flatten(2).transpose(1,2)
    norm = pooled.norm(dim=1,keepdim=True).clamp_min(1e-12)
    return (cells@coef)/norm[:,None,:]


def compress(maps):
    residual = maps-maps.mean(1,keepdim=True)
    scale = residual.abs().amax((1,2)).clamp_min(1e-4)/127
    code = torch.round(residual/scale[:,None,None]).clamp(-127,127).to(torch.int8)
    return code,scale


def train_heads(pixels,ids,visible):
    info = read(BASE/'fits.json')
    require(info['source']==identity(),'Changed source configuration')
    audit(info['oof'])
    load_nested(BASE)
    nested = read(BASE/'nested.json')['temperatures']
    feat = crops(pixels,ids)
    logits = np.zeros((6,len(TRAIN_SIZES),len(pixels),5),np.float32)
    result = []
    for omit,mode in enumerate(REGIMES):
        for f in range(3):
            key = f'{mode}_x{f}'
            folds = info['oof']['folds'][key]['splits']
            for j,split in enumerate(folds):
                # Keep the nested fit's original group order and full held matrix
                # multiplication. Reordering training rows changes float32 reductions.
                groups = [ids_for(np.array(g['valid']),bands('x',f)[0]) for g in folds]
                groups = [rows[visible[rows]] for rows in groups]
                train,val = np.concatenate(groups[:j]+groups[j+1:]),groups[j]
                w,b,labels = ridge(feat[0,train],torch.as_tensor(LABELS[train//605],device='cuda'))
                require(labels.tolist()==list(range(omit,5)) and not np.isin(val,train).any(),
                        'OOF verifier overlap')
                beta = nested[key][j]
                for i in range(len(TRAIN_SIZES)):
                    logits[3*omit+f,i,val,omit:] = (feat[i,val]@w+b).cpu().numpy()*beta
                result.append((3*omit+f,omit,val,w,b,beta))
    return result,logits


def test_heads(visible):
    old = read(PRIOR/'fits.json')
    result = []
    for omit,mode in enumerate(REGIMES):
        for f in range(3):
            head = weights(f'{mode}_x{f}',old['support'])['crop']
            keep = bands('x',f)[1][STARTS%605]&visible[STARTS]
            result.append((omit,omit,STARTS[keep],head['coef'].cuda(),head['bias'].cuda(),1.))
    return result


@torch.inference_mode()
def extract(pixels,ids,heads,conditions,n_sets):
    net = ResNet50()
    net.load_state_dict(torch.load(WEIGHTS,map_location='cpu',weights_only=True))
    net.to('cuda',memory_format=torch.channels_last).eval()
    outputs = []
    def capture(module,args,value):
        outputs.append(value)
    handle = net.layer4.register_forward_hook(capture)
    shape = (n_sets,len(conditions),len(pixels))
    residual = np.zeros((*shape,16,5),np.int8)
    scale = np.zeros(shape,np.float32)
    scores = np.zeros((*shape,5),np.float32)
    clarity = np.zeros(shape[1:],np.float32)
    membership = np.zeros((len(heads),len(pixels)),bool)
    occupied = np.zeros((n_sets,len(pixels)),bool)
    for j,(k,_,rows,*_) in enumerate(heads):
        require(not occupied[k,rows].any(),'Two heads on one view')
        membership[j,rows] = occupied[k,rows] = True
    peak = 0.
    for batch in np.array_split(ids,(len(ids)+191)//192):
        x = fit.minibatch(torch.from_numpy(pixels[batch]).cuda())
        assignments = [(np.flatnonzero(m[batch]),head) for m,head in zip(membership,heads)
                       if m[batch].any()]
        for i,tag in enumerate(conditions):
            img = transform(x,tag)
            pooled = net(img)
            layer = outputs.pop()
            require(layer.shape[-2:]==(4,4),'Wrong spatial resolution')
            clarity[i,batch] = sharpness(img).cpu().numpy()
            for sel,(k,omit,_,w,b,beta) in assignments:
                rows = batch[sel]
                p = pooled[sel]
                maps = spatial_maps(layer[sel],p,w)
                score = (torch.nn.functional.normalize(p,dim=1)@w+b)*beta
                err = ((maps.mean(1)+b)*beta-score).abs().max()
                peak = max(peak,float(err))
                compressed,step = compress(maps*beta)
                residual[k,i,rows,:,omit:] = compressed.cpu().numpy()
                scale[k,i,rows] = step.cpu().numpy()
                scores[k,i,rows,omit:] = score.cpu().numpy()
    handle.remove()
    require(peak<.0001 and np.isfinite(scores).all() and
            np.all((scale>0)==occupied[:,None]),'Invalid activation map or coverage')
    return scores,residual,scale,clarity,peak


def run(test):
    scenes,_,_ = init()
    OUT.mkdir(exist_ok=True,parents=True)
    pixels = np.load(CACHE/'clean.npy',mmap_mode='r')
    visible = np.load(CACHE/'boxes.npy')[0].reshape(-1,4).any(1)
    log = dict(plan=digest(PAPER/'PLAN.md'),code=digest(Path(__file__)),
               nested=digest(BASE/'nested.json'),torch=str(torch.__version__))
    if test:
        require(read(OUT/'models.json')['train']==digest(OUT/'train.json'),'Models not frozen')
        ids = STARTS[visible[STARTS]]
        scores,maps,scale,q,err = extract(pixels,ids,test_heads(visible),CONDITIONS,2)
        scores = scores[:,:,STARTS]
        with np.load(RQ4/'evidence.npz') as z:
            previous = z['scores']
        with np.load(BASE/'sharpness.npz') as z:
            prior_q = z['sharpness']
        gap = float(np.abs(previous-scores[:,:len(LEVELS)]).max())
        require(gap<1e-4 and np.allclose(prior_q,q[:len(LEVELS),STARTS],atol=1e-5),
                'Original image path changed')
        path = OUT/'maps.npz'
        np.savez_compressed(path,residual=maps[:,:,STARTS],scale=scale[:,:,STARTS],
                            scores=scores[:,len(LEVELS):],clarity=q[len(LEVELS):,STARTS])
        write(OUT/'manifest.json',dict(log,sha256=digest(path),error=err,parent_error=gap,
              models=digest(OUT/'models.json'),levels=list(CONDITIONS)))
        print('Test maps',err,gap,path.stat().st_size,flush=True)
    else:
        valid = ids_for(scenes,np.ones(605,bool))
        ids = valid[visible[valid]]
        heads,scores = train_heads(pixels,ids,visible)
        batched,maps,scale,q,err = extract(pixels,ids,heads,TRAIN_SIZES,6)
        gap = float(np.abs(batched-scores).max())
        require(gap<1e-4,'Training projection mismatch')
        files = {}
        for k in range(6):
            name = f'train_{k}.npz'
            np.savez(OUT/name,scores=scores[k],residual=maps[k],scale=scale[k],clarity=q)
            files[name] = digest(OUT/name)
        write(OUT/'train.json',dict(log,files=files,error=err,projection_error=gap,
                                    levels=list(TRAIN_SIZES)))
        print('Training maps',err,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test',action='store_true')
    run(parser.parse_args().test)
