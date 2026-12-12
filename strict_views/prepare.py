"""Verify original PNGs, then build pixel-only caches. No fitted quantities."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .protocol import CLASSES,DOCS,GRID,LABELS,OUT,ROOT,digest,plan,read,require,write

CACHE = OUT / 'pixels'
MODES = ('clean','jitter2','jitter4','frame')
DATA = ROOT / 'dataset'
KEYS = {tuple(p):i for i,p in enumerate(GRID)}


def identity(name):
    fields = name.split('_')
    xyz = tuple(float(f) for f in fields[1:6:2])
    asset = name.split('_tar_')[1].split('_scene')[0]
    label = [c.lower() for c in CLASSES].index(fields[8].lower())
    return label, KEYS[xyz], asset


def resized(im):
    return np.asarray(im.resize((128,128), Image.Resampling.BILINEAR))


def checked_image(path, keys):
    data = path.read_bytes()
    keys.append([path.name,hashlib.sha256(data).hexdigest()])
    with Image.open(BytesIO(data)) as im:
        return im.convert('RGB')


def verify_names(keys, expected):
    actual = hashlib.sha256(json.dumps(sorted(keys),separators=(',',':')).encode()).hexdigest()
    require(actual == expected, 'Source image inventory or PNG bytes changed')


def jitter(boxes, s, radius):
    rng = np.random.default_rng([20261210,s,radius])
    z = np.clip(boxes+rng.integers(-radius,radius+1,size=boxes.shape),0,256)
    valid = (boxes[:,2:]>boxes[:,:2]).all(1) & (z[:,2:]>z[:,:2]).all(1)
    z[~valid] = 0
    return z


def process_scene(s):
    directory = DATA/f'multiview_imgs/{s:02d}'
    metadata = directory/'bboxes.json'
    pins = read(DOCS/'sources.json')[str(s)]
    require(digest(metadata) == pins['annotations'], 'Annotation identity changed')
    rows = read(metadata)
    names = sorted(rows,key=lambda n:identity(n)[1])
    records = [identity(n) for n in names]
    require([p[1] for p in records]==list(range(605)), 'Missing or duplicated view')
    require({p[0] for p in records}=={LABELS[s-1]} and len({p[2] for p in records})==1, 'Asset mismatch')
    b = np.array([rows[n] for n in names],dtype=np.int16)
    require(np.all((b>=0)&(b<=256)), 'Bad annotation')
    valid = (b[:,2:]>b[:,:2]).all(1)
    b[~valid] = 0
    boxes = np.stack([b,jitter(b,s,2),jitter(b,s,4)]).astype(np.int16)
    keys=[]
    # Each process owns a disjoint 605-row range.
    arrays=[np.load(CACHE/(mode+'.npy'),mmap_mode='r+')[605*(s-1):605*s] for mode in MODES]
    for i,name in enumerate(names):
        im = checked_image(directory/name,keys)
        require(im.size==(256,256), 'Wrong scene image shape')
        arrays[3][i] = resized(im)
        for j,box in enumerate(boxes[:,i]):
            arrays[j][i] = resized(im.crop(tuple(box))) if box.any() else 0
    verify_names(keys,pins['images'])
    return boxes,records[0][2]


def upstream():
    seen=set()
    pixel=np.empty((3025,128,128,3),dtype='uint8')
    keys=[]
    assets={}
    for file in sorted((DATA/'train_605').glob('*/*.png')):
        label,v,asset=identity(file.name)
        i=605*label+v
        require(i not in seen,'Duplicated asset-view key in train_605')
        seen.add(i)
        require(assets.setdefault(label,asset)==asset,'More than one upstream asset per label')
        pixel[i]=resized(checked_image(file,keys))
    require(len(seen)==3025, 'Incomplete train_605')
    verify_names(keys,read(DOCS/'sources.json')['train_605']['images'])
    np.save(CACHE/'upstream.npy',pixel)
    return assets


def pixel_identity():
    return {file.name:digest(file) for file in sorted(CACHE.glob('*.npy'))}


def build(workers):
    CACHE.mkdir(exist_ok=True,parents=True)
    require(not (CACHE/'complete.json').exists(), 'This cache is already sealed. Run the experiment or archive it before rebuilding.')
    for mode in MODES:
        np.lib.format.open_memmap(CACHE/(mode+'.npy'),mode='w+',dtype='uint8',shape=(150*605,128,128,3))
    assets=upstream()
    boxes=[]
    with ProcessPoolExecutor(workers) as pool:
        for s,(b,asset) in enumerate(pool.map(process_scene,range(1,151)),1):
            require(assets[LABELS[s-1]]==asset,'Unexpected vehicle identity')
            boxes.append(b)
            if s%25==0:
                print('Checked',s,'scenes',flush=True)
    boxes=np.stack(boxes,axis=1)
    np.save(CACHE/'boxes.npy',boxes)
    design=plan(boxes[0].any(2))
    write(OUT/'split.json',design)
    write(CACHE/'complete.json',{'split_sha256':digest(OUT/'split.json'),'assets':assets,
                                 'pixels':pixel_identity(),'prepare_sha256':digest(Path(__file__))})
    print('Quarantined',design['quarantine'],'fit',len(design['training_scenes']))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=6)
    build(cli.parse_args().workers)
