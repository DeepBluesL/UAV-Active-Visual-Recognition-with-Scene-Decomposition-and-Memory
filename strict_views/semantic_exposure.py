"""Controlled augmentation of the fusion training rows. No new classifier or gate fit."""
from pathlib import Path
import numpy as np

from .protocol import LABELS, ROOT, digest, read, write, require
from .semantic_evidence import OUT, PAPER, SUBSETS, signals, subset
from .adaptive_fusion import PAPER as BASE, OUT as PREV, logistic


def locations(count):
    rng = np.random.default_rng(41371)
    return [(height,width,rng.integers(0,129-height,count),rng.integers(0,129-width,count))
            for height,width in ((48,80),(80,48))]


def render():
    import torch
    from .semantic_maps import (init,CACHE,fit,ids_for,train_heads,WEIGHTS,ResNet50,
                                spatial_maps,compress,sharpness)
    scenes,_,_ = init()
    pixels = np.load(CACHE/'clean.npy',mmap_mode='r')
    visible = np.load(CACHE/'boxes.npy')[0].reshape(-1,4).any(1)
    rows = ids_for(scenes,np.ones(605,bool))
    ids = rows[visible[rows]]
    heads,_ = train_heads(pixels,ids,visible)
    regions = locations(len(pixels))
    net = ResNet50()
    net.load_state_dict(torch.load(WEIGHTS,map_location='cpu',weights_only=True))
    net.to('cuda',memory_format=torch.channels_last).eval()
    shape = (6,2,len(pixels))
    code = np.zeros((*shape,16,5),np.int8)
    scale = np.zeros(shape,np.float32)
    score = np.zeros((*shape,5),np.float32)
    q = np.zeros(shape[1:],np.float32)
    linear = torch.arange(128,device='cuda')
    member = np.zeros((len(heads),len(pixels)),bool)
    for i,head in enumerate(heads):
        member[i,head[2]] = True
    with torch.inference_mode():
        for batch in np.array_split(ids,(len(ids)+191)//192):
            raw = fit.minibatch(torch.from_numpy(pixels[batch]).cuda())
            for i,(height,width,top,left) in enumerate(regions):
                dy = linear[None,:]-torch.as_tensor(top[batch,None],device='cuda')
                dx = linear[None,:]-torch.as_tensor(left[batch,None],device='cuda')
                hide = ((dy>=0)&(dy<height))[:,:,None]&((dx>=0)&(dx<width))[:,None,:]
                require((hide.sum((1,2))==3840).all(),'Wrong occlusion area')
                img = raw.masked_fill(hide[:,None],0)
                q[i,batch] = sharpness(img).cpu().numpy()
                x = net.maxpool(net.relu(net.bn1(net.conv1(img))))
                layer = net.layer4(net.layer3(net.layer2(net.layer1(x))))
                pooled = net.avgpool(layer).flatten(1)
                for m,(k,omit,_,w,b,beta) in zip(member,heads):
                    sel = np.flatnonzero(m[batch])
                    if not len(sel):
                        continue
                    view = batch[sel]
                    maps = spatial_maps(layer[sel],pooled[sel],w)
                    scores = torch.nn.functional.normalize(pooled[sel],dim=1)@w+b
                    require((maps.mean(1)+b-scores).abs().max()<1.e-4,'CAM mismatch')
                    z,s = compress(maps*beta)
                    code[k,i,view,:,omit:] = z.cpu().numpy()
                    scale[k,i,view] = s.cpu().numpy()
                    score[k,i,view,omit:] = (scores*beta).cpu().numpy()
    return score,q,code,scale


def train():
    from .fusion_fit import audit,training_rows
    log = read(BASE/'fits.json')['oof']
    audit(log)
    old = read(OUT/'train.json')
    require(read(OUT/'models.json')['train']==digest(OUT/'train.json'),'Previous training changed')
    score,q,code,scale = render()
    summary = dict(code=digest(Path(__file__)),plan=digest(PAPER/'EXPOSURE.md'),
                   primary=digest(OUT/'models.json'),models={},counts={})
    for k in range(6):
        omit,f = divmod(k,3)
        mode = ('all_train','omit_hatch_train')[omit]
        file = OUT/f'train_{k}.npz'
        require(digest(file)==old['files'][file.name],'OOF rows changed')
        with np.load(file) as z:
            data = [np.concatenate((z[name],array)) for name,array in zip(
                ('scores','clarity','residual','scale'),(score[k],q,code[k],scale[k]))]
        for tag in ('18','50'):
            for seed in (42,43,44):
                key = f'{mode}_{tag}_x{f}_{seed}'
                path = PREV/(key+'.npz')
                training_rows(log['fits'][key],log['folds'][f'{mode}_x{f}']['splits'],
                              path,data[0][:3],omit,f)
                with np.load(path) as z:
                    a,b,p,g = [z[v] for v in ('a','b','prob','gate')]
                truth = p[b].argmax(1)==LABELS[a//605]
                rows = []
                for i in range(5):
                    frames = [tuple(arr[i,ids] for arr in data) for ids in (a,b)]
                    d,_,blocks = signals(g,*frames,p[a],p[b],omit)
                    sel = (g>=0)!=(d>=0)
                    require((frames[0][3]>0).all() and (frames[1][3]>0).all(),'Missing view')
                    offset = np.log(np.maximum(abs(d[sel].astype(float)),1e-10))-np.log(
                             np.maximum(abs(g[sel].astype(float)),1e-10))
                    rows.append((offset,(d[sel]>=0)==truth[sel],{k:z[sel] for k,z in blocks.items()}))
                offsets,wins = [np.concatenate(z) for z in list(zip(*rows))[:2]]
                blocks = {k:np.vstack([r[2][k] for r in rows]) for k in rows[0][2]}
                summary['counts'][key] = [len(r[0]) for r in rows]
                summary['models'][key] = {name:logistic(subset(blocks,name),wins,offsets,
                                           np.ones(len(wins))) for name in SUBSETS}
        print(mode,f,'refit',flush=True)
    write(OUT/'exposure.json',summary)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        train()
