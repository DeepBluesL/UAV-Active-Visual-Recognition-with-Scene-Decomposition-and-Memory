"""Definitions shared by the extraction environment and the NumPy-only audit."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..protocol import (ROOT, DOCS, LABELS, TEST, GRID, bands, partition, read, require,
                        index_digest, write)

PAPER = ROOT/'docs/backbone_study'
OUT = ROOT/'output/backbone_study'
CODE = Path(__file__).parent
CACHE = ROOT/'output/strict_views/pixels'
WEIGHTS = OUT/'weights'
PYTORCH = 'https://download.pytorch.org/models/'
CHECKPOINTS = {
    'r50v2':(PYTORCH+'resnet50-11ad3fa6.pth',
             '11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca',2048),
    'convnext':(PYTORCH+'convnext_tiny-983f1562.pth',
                '983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d',768),
    'swin':(PYTORCH+'swin_t-704ceda3.pth',
            '704ceda373461b0a224fcdddd75cd2a5e9f8064512ed47adbddef7f343fd147b',768),
    'dino':('https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth',
            'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9',384)
}
MODELS = tuple(CHECKPOINTS)
SEEDS = (42,43,44)
SCALES = ('native','224')
TRAIN_LEVELS = (128,32,8)
TEST_LEVELS = (128,64,32,16,8,'center','corners')
V1 = 'v1'
COMPARED = (V1,*MODELS)


def sha(path):
    # The extraction environment also supports Python 3.10.
    h = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024**2),b''):
            h.update(chunk)
    return h.hexdigest()


def checkpoint(name):
    url,digest,_ = CHECKPOINTS[name]
    path = WEIGHTS/url.split('/')[-1]
    require(sha(path)==digest,f'Unexpected weights for {name}')
    return path


def identity(*modules):
    files = [CODE/'common.py',PAPER/'PLAN.md',DOCS/'context_edges.json',DOCS/'split.json',
             DOCS/'fits.json',ROOT/'docs/adaptive_fusion/fits.json']
    files.extend(CODE/(m+'.py') for m in modules)
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}


def cohort():
    train,parked,groups = partition(read(DOCS/'context_edges.json'))
    info = read(DOCS/'split.json')
    require((len(train),len(parked),len(TEST))==(82,18,50)
            and np.array_equal(train,info['training_scenes'])
            and not np.intersect1d(groups[train-1],groups[TEST-1]).size,'Scene leak')
    for f in range(3):
        allowed,held = bands('x',f)
        row, = [r for r in info['folds'] if r['fold']==f and r['mode']=='x']
        require(np.abs(GRID[allowed,0,None]-GRID[held,0]).min()>=20
                and index_digest(np.tile(allowed,5))==row['upstream_ids_sha256'],
                'Spatial split changed')
    return train,groups


def visible():
    return np.load(CACHE/'boxes.npy',mmap_mode='r')[0].reshape(-1,4).any(1)


def indices(scenes,mask):
    return ((np.asarray(scenes)[:,None]-1)*605+np.flatnonzero(mask)).ravel()


def side(name,scale):
    require(name in MODELS and scale in SCALES,'Bad model or input grid')
    return 224 if scale=='224' else (126 if name=='dino' else 128)


def validate_pixels(*keys):
    hashes = read(DOCS/'fits.json')['inputs']['pixels']
    for name in keys:
        require(sha(CACHE/name)==hashes[name],f'Changed pixel cache {name}')


if __name__=='__main__':
    from urllib.request import urlopen
    from shutil import copyfileobj
    WEIGHTS.mkdir(exist_ok=True,parents=True)
    for name,(url,digest,_) in CHECKPOINTS.items():
        dest = WEIGHTS/url.split('/')[-1]
        if not dest.exists():
            part = dest.with_suffix('.part')
            with urlopen(url,timeout=180) as source, part.open('wb') as target:
                copyfileobj(source,target)
            require(sha(part)==digest,'Download hash mismatch')
            part.replace(dest)
        print(name,checkpoint(name).name,digest)
