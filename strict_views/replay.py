"""Rebuild held-out RGB inputs from PNG, replay saved networks and refit tree controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')

import numpy as np
from PIL import Image

from .protocol import ROOT, DOCS, OUT, TEST, CLASSES, GRID, read, require, digest, write

PIXELS = OUT/'pixels'
DATA = ROOT/'dataset'
CHANNELS = ('clean','jitter2','jitter4','frame')


def xyz(name):
    return tuple(float(x) for x in name.split('_')[1:6:2])


def resize(image):
    return np.asarray(image.resize((128,128),Image.Resampling.BILINEAR))


def raw_scene(s):
    folder = DATA/'multiview_imgs'/f'{s:02d}'
    rows = read(folder/'bboxes.json')
    names = sorted(rows,key=xyz)
    require(np.array_equal([xyz(n) for n in names],GRID),'Grid mismatch')
    label, = {CLASSES.index(next(k for k in CLASSES if k.lower()==n.split('_')[8].lower()))
              for n in names}
    original = np.array([rows[n] for n in names],dtype=np.int64)
    usable = np.all(original[:,2:]>original[:,:2],axis=1)
    boxes = []
    for radius in [0,2,4]:
        rng = np.random.default_rng([20261210,s,radius])
        jitter = rng.integers(-radius,radius+1,size=original.shape)
        b = np.clip(original+jitter,0,256)
        b[~usable | np.any(b[:,2:]<=b[:,:2],axis=1)] = 0
        boxes.append(b)
    if s in TEST:
        pixels = [np.load(PIXELS/(m+'.npy'),mmap_mode='r') for m in CHANNELS]
        for j,name in enumerate(names):
            i = (s-1)*605+j
            with Image.open(folder/name) as source:
                image = source.convert('RGB')
            require(np.array_equal(resize(image),pixels[3][i]),f'Full frame {i}')
            for k,arr in enumerate(boxes):
                box = arr[j]
                if box.any():
                    require(np.array_equal(resize(image.crop(tuple(box))),pixels[k][i]),
                            f'Crop {i} channel {k}')
                else:
                    require(not pixels[k][i].any(),'Non-empty invalid crop')
    return label, boxes


def upstream_pixels():
    pixels = np.load(PIXELS/'upstream.npy',mmap_mode='r')
    seen = set()
    index = {tuple(row):i for i,row in enumerate(GRID)}
    for path in (DATA/'train_605').glob('*/*.png'):
        label = [c.lower() for c in CLASSES].index(path.name.split('_')[8].lower())
        i = label*605+index[xyz(path.name)]
        with Image.open(path) as image:
            require(i not in seen and np.array_equal(resize(image.convert('RGB')),pixels[i]),
                    'train_605 pixel mismatch')
        seen.add(i)
    require(len(seen)==3025,'Incomplete upstream images')
    return pixels


def run(workers):
    with ProcessPoolExecutor(workers) as pool:
        records = list(pool.map(raw_scene,range(1,151)))
    labels, raw = zip(*records)
    boxes = np.stack(raw,axis=1)
    require(np.array_equal(boxes,np.load(PIXELS/'boxes.npy')), 'Original box reconstruction failed')
    boxes = boxes.reshape(3,-1,4)
    inputs = [np.load(PIXELS/(m+'.npy'),mmap_mode='r') for m in CHANNELS]
    up = upstream_pixels()
    print('Verified all held-out pixel inputs, train_605 and box coordinates.',flush=True)
    import torch
    from sklearn.ensemble import ExtraTreesClassifier
    from demo.classifier import ResNet18, MEAN, STD
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    net = ResNet18(5).to('cuda',memory_format=torch.channels_last).eval()
    mean, std = (torch.as_tensor(x,device='cuda') for x in (MEAN,STD))
    log = {'test_png':len(TEST)*605,'test_rgb_inputs':len(TEST)*605*4,
           'upstream_png':len(up),'scene_box_rows':len(labels)*605,
           'network_probability_rows':0,'tree_probability_rows':0,'max_abs':0.,
           'top1_disagreements':0,'atol':1e-4,'folds':[],'script_sha256':digest(Path(__file__))}

    def compare(actual, stored, key):
        diff = float(np.max(np.abs(actual-stored)))
        require(np.isfinite(diff) and diff<=log['atol'],f'{key} probability mismatch: {diff}')
        require(np.array_equal(actual.argmax(1),stored.argmax(1)),f'{key} label mismatch')
        log['max_abs'] = max(log['max_abs'],diff)
        log[key+'_probability_rows'] += len(actual)

    @torch.inference_mode()
    def replay(pixels,ids,stored):
        probs = []
        for lo in range(0,len(ids),192):
            batch = torch.from_numpy(pixels[ids[lo:lo+192]]).cuda().float()
            x = (batch.permute(0,3,1,2)/255.-mean)/std
            probs.append(net(x).softmax(1).cpu().numpy())
        compare(np.concatenate(probs),stored,'network')

    fits = read(OUT/'checked/fits.json')['fits']
    require(len(fits)==15,'Require all folds')
    for name, fit in fits.items():
        folder = OUT/'runs'/name
        require(all(digest(folder/k)==v for k,v in fit['sha256'].items()),'Changed fit files')
        with np.load(folder/'probabilities.npz',allow_pickle=False) as z:
            ids, train = z['ids'], z['fit_ids']
            for key,views in [('crop',[0,1,2]),('aug_crop',[0,1,2]),('frame',[3]),('upstream',[])]:
                net.load_state_dict(torch.load(folder/(key+'.pt'),map_location='cpu',weights_only=True))
                for j,v in enumerate(views):
                    replay(inputs[v],ids,z[key][j])
                if key=='upstream' and 'upstream_ids' in z:
                    replay(up,z['upstream_ids'],z['upstream'])
                    with np.load(OUT/'active'/name/'walk.npz',allow_pickle=False) as walk:
                        require(np.array_equal(ids,walk['history'][:,0]),'Unpaired active rows')
                        ok = boxes[0,ids].any(1)
                        require(not walk['p'][~ok].any(),'Active score on invisible input')
                        replay(inputs[0],ids[ok],walk['p'][ok])
            for key in ['geometry','aug_geometry','xyz']:
                def features(rows,level):
                    pos = GRID[rows%605]
                    return pos if key=='xyz' else np.c_[boxes[level,rows],pos]
                forest = ExtraTreesClassifier(n_estimators=64,random_state=fit['identity']['seed'],n_jobs=6)
                forest.fit(features(train,z['train_noise'] if key=='aug_geometry' else 0),
                           np.array(labels)[train//605])
                for j,stored in enumerate(z[key]):
                    compare(forest.predict_proba(features(ids,j)).astype('float32'),stored,'tree')
        log['folds'].append(name)
        print(name,'verified',flush=True)
    write(OUT/'checked/replay.json',log)
    print(log)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=6)
    run(parser.parse_args().workers)
