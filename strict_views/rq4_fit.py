"""Change verifier detail only. Fit training temperatures before opening test features."""
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.model_selection import GroupKFold

from map_baseline.features import ResNet50
from .reliable_fit import (init, CACHE, WEIGHTS, fit, ridge, calibrate, ids_for,
                           features, SAVE, DOC, index_digest)
from .reliable_replay import OrderedGate
from .reliability import OUT as PREV, PAPER as PRIOR, cohort, sources
from .protocol import TEST, LABELS, read, write, digest, require, bands
from .rq4 import (OUT, PAPER, LEVELS, REGIMES, STARTS, pairs, reference, inputs)
from .active import gate_input


def degrade(x, side):
    if side == 128:
        return x
    require(side in LEVELS and x.shape[-2:] == (128,128), 'Bad crop size')
    if side in ('center','corners'):
        masked = x.clone()
        if side == 'center':
            masked[:,:,32:96,32:96] = 0
        else:
            for i in (0,96):
                for j in (0,96):
                    masked[:,:,i:i+32,j:j+32] = 0
        return masked
    small = F.avg_pool2d(x, 128//side)
    return F.interpolate(small, size=128, mode='bilinear', align_corners=False)


def encode(pixels, rows):
    net = ResNet50()
    net.load_state_dict(torch.load(WEIGHTS, map_location='cpu', weights_only=True))
    net.to('cuda', memory_format=torch.channels_last).eval()
    table = torch.full((len(LEVELS),len(pixels),2048),float('nan'),device='cuda')
    for part in np.array_split(rows,(len(rows)+191)//192):
        x = fit.minibatch(torch.from_numpy(pixels[part]).cuda())
        for i, side in enumerate(LEVELS):
            table[i,part] = F.normalize(net(degrade(x,side)),dim=1)
    require(torch.isfinite(table[:,rows]).all(), 'Bad embeddings')
    return table


def temperatures(train, ids, bg, previous):
    y = LABELS[ids//605]
    groups = bg[ids//605]
    classes, target = np.unique(y,return_inverse=True)
    labels = torch.as_tensor(y,device='cuda')
    out = np.full((len(LEVELS),len(ids),len(classes)),np.nan)
    folds = []
    for a,b in GroupKFold(4).split(ids,y,groups):
        require(not np.intersect1d(groups[a],groups[b]).size,'Calibration leakage')
        folds.append(np.unique(groups[b]).tolist())
        coef,bias,present = ridge(train[0,ids[a]],labels[a])
        require(np.array_equal(present.cpu().numpy(),classes),'Missing class')
        for i in range(len(LEVELS)):
            out[i,b] = (train[i,ids[b]]@coef+bias).cpu().numpy()
    require(np.isfinite(out).all() and folds==previous['groups'], 'Calibration folds changed')
    beta = [calibrate(raw,target) for raw in out]
    correct = (out.argmax(-1)==target).sum(1).tolist()
    require(np.isclose(beta[0],previous['inverse_temperature'],rtol=1e-5)
            and correct[0]==previous['oof_correct'], 'Clean calibration changed')
    return dict(beta=beta,correct=correct,n=len(ids),groups=folds)


def fit_all(scenes,pixels,visible,old):
    ids = ids_for(scenes,np.ones(605,bool))
    train = encode(pixels,ids[visible[ids]])
    result = {}
    for omit,mode in enumerate(REGIMES):
        allowed,bg = cohort(omit)
        require(not np.intersect1d(allowed,TEST).size and
                not np.intersect1d(bg[allowed-1],bg[TEST-1]).size, 'Scene leakage')
        for f in range(3):
            key = f'{mode}_x{f}'
            prev = old['support'][key]
            ids = ids_for(allowed,bands('x',f)[0])
            mask = np.zeros(len(visible),bool)
            mask[ids] = visible[ids]
            require(index_digest(mask)==prev['row_digest'] and prev['scenes']==allowed.tolist(),
                    'Unexpected training rows')
            result[key] = temperatures(train,np.flatnonzero(mask),bg,prev['crop'])
            print(key,'OOF correct',result[key]['correct'],flush=True)
    return result


def weights(key, record):
    file = PREV/(key+'.pt')
    require(digest(file)==record[key]['sha256'], 'Changed head or gate')
    return torch.load(file,map_location='cpu',weights_only=True)


def held_scores(pixels,visible,old):
    test = encode(pixels,STARTS[visible[STARTS]])
    scores = np.zeros((2,len(LEVELS),len(STARTS),5),np.float32)
    for omit,mode in enumerate(REGIMES):
        for f in range(3):
            ix = np.flatnonzero(bands('x',f)[1][STARTS%605]&visible[STARTS])
            head = weights(f'{mode}_x{f}',old['support'])['crop']
            require(head['classes'].tolist()==list(range(omit,5)),'Bad class order')
            coef,bias = head['coef'].cuda(),head['bias'].cuda()
            for i in range(len(LEVELS)):
                scores[omit,i,ix,omit:] = (test[i,STARTS[ix]]@coef+bias).cpu().numpy()
    with np.load(PRIOR/'actions.npz') as z:
        require(np.array_equal(scores[:,0],z['support'][:,:,:5]), 'Clean verifier changed')
    return scores


def gate_scores(boxes,old):
    # Each possible directed memory pair is evaluated once per model and target seed.
    obs, hashes = features(TEST.tolist(),boxes)
    require(hashes==read(SAVE/'test_features.json') and
            digest(SAVE/'test_features.json')==read(DOC/'fits.json')['test_features'],
            'Changed gate inputs')
    histories,prob,_ = reference()
    packet = {}
    for t in range(3):
        a,b = pairs(histories,t)
        values = np.full((2,2,3,len(a),2),np.nan,np.float32)
        for f in range(3):
            keep = bands('x',f)[1]
            ix = np.flatnonzero(keep[STARTS[a]%605])
            require(keep[STARTS[b[ix]]%605].all(), 'History crossed a held band')
            u,v = a[ix],b[ix]
            for j,tag in enumerate(('50','18')):
                p = torch.as_tensor(prob[j][t],device='cuda')
                x = gate_input(obs[STARTS[u]],p[u],obs[STARTS[v]],p[v])
                for s in range(3):
                    state = weights(f'x{f}_{s+42}',old['fits'])
                    for omit,mode in enumerate(REGIMES):
                        net = OrderedGate(state[mode+'_'+tag][1],False).cuda().eval()
                        values[omit,j,s,ix] = net(x).cpu().numpy()
        require(np.isfinite(values).all(), 'Missing gate logits')
        packet[f'g{t}'] = values
    return packet


@torch.inference_mode()
def run():
    scenes,_,_ = init()
    OUT.mkdir(parents=True,exist_ok=True)
    old = read(PRIOR/'fits.json')
    require(old['source']==sources(), 'Changed parent fits')
    boxes = np.load(CACHE/'boxes.npy')[0]
    visible = boxes.reshape(-1,4).any(1)
    pixels = np.load(CACHE/'clean.npy',mmap_mode='r')
    meta = dict(inputs=inputs(),code=digest(Path(__file__)),plan=digest(PAPER/'PLAN.md'),
                levels=list(LEVELS),torch=str(torch.__version__))
    meta['calibration'] = fit_all(scenes,pixels,visible,old)
    write(OUT/'temperatures.json',meta)
    print('Temperatures frozen. Starting test encoding.',flush=True)
    scores = held_scores(pixels,visible,old)
    packet = gate_scores(boxes,old)
    path = OUT/'evidence.npz'
    np.savez_compressed(path,scores=scores,**packet)
    write(OUT/'manifest.json',dict(meta,sha256=digest(path)))
    print('Saved evidence packet',path.stat().st_size,flush=True)


if __name__=='__main__':
    run()
