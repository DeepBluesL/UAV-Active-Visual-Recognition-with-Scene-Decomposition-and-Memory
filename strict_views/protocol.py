"""Frozen scene groups, buffered spatial splits and matched training counts."""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs/strict_views'
OUT = ROOT / 'output/strict_views'
GRID = np.array(list(itertools.product(range(-50,51,10), range(-50,51,10), range(-100,-59,10))), dtype=np.int16)
SCENES = np.arange(1,151)
TRAIN = SCENES[(SCENES - 1) % 30 < 20]
SIMPLE = SCENES[np.isin((SCENES - 1) % 30, range(20,25))]
HARD = SCENES[(SCENES - 1) % 30 >= 25]
TEST = np.sort(np.r_[SIMPLE, HARD])
CLASSES = ['Hatchback','Pickup','Sedan','Sportscar','SUV']
LABELS = np.array([0,1,3,2,4])[(SCENES-1)//30]
SEEDS = {'x': (42,43,44), 'y': (42,), 'matched': (42,)}
WEIGHTS = ROOT / 'output/demo/cache/resnet18-f37072fd.pth'
PRETRAINED = 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(file):
    with file.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_bytes((json.dumps(data, indent=2, allow_nan=False)+'\n').encode())
    tmp.replace(path)


def components(record):
    ids = SCENES.copy()
    for a,b,*_ in record['border_pairs']+record['near_pairs']:
        require(1 <= a < b <= 150, 'Illegal scene pair')
        i,j = ids[a-1],ids[b-1]
        ids[ids == max(i,j)] = min(i,j)
    return ids


def partition(record):
    ids = components(record)
    linked = np.isin(ids[TRAIN-1], ids[TEST-1])
    fit, parked = TRAIN[~linked], TRAIN[linked]
    require(set(LABELS[fit-1]) == set(range(5)), 'Lost a training class')
    return fit, parked, ids


def claim_guard(evaluation='same_asset'):
    if evaluation != 'same_asset':
        raise ValueError('Only same-asset exploratory reevaluation is supported. '
                         'The five assets and all test scenes have been inspected.')


def bands(axis, fold):
    require(axis in SEEDS and fold in (0,1,2), 'Unknown fold')
    coord = GRID[:, 1 if axis == 'y' else 0]
    block = np.array_split(np.unique(coord), 3)[fold]
    distance = np.abs(coord[:,None] - block).min(1)
    return distance > 10, distance == 0


def masks(visible, fit, axis, fold):
    """Return train_605 [class,view], scene fit [scene,view], and scored view masks."""
    allowed, scored = bands(axis, fold)
    source = np.tile(allowed, (5,1))
    scene = np.isin(SCENES,fit)[:,None] & visible & allowed[None,:]
    if axis == 'matched':
        rng = np.random.default_rng(20261210+fold)
        for row in source:
            n = int(row.sum())
            row[:] = False
            row[rng.choice(len(row), n, replace=False)] = True
        for i in fit-1:
            n = int(scene[i].sum())
            scene[i] = False
            scene[i,rng.choice(np.flatnonzero(visible[i]),n,replace=False)] = True
    else:
        require(not source[:,~allowed].any() and not scene[:,~allowed].any(), 'View overlap')
    require(not scene[TEST-1].any() and not scene[~visible].any(), 'Scene overlap or empty box')
    return source, scene, scored


def fold_summary(visible, fit, axis, fold):
    source, scene, scored = masks(visible,fit,axis,fold)
    return {'mode':axis,'fold':fold,'training_crops':int(source.sum()),
            'training_scene_frames':int(scene.sum()),'views_per_test_scene':int(scored.sum()),
            'upstream_ids_sha256':index_digest(source),'fit_ids_sha256':index_digest(scene),
            'test_ids_sha256':index_digest(scored),
            'n_fit_by_scene':scene.sum(1).tolist()}


def index_digest(mask):
    return hashlib.sha256(np.flatnonzero(mask).astype('<i8').tobytes()).hexdigest()


def plan(visible):
    fit, parked, groups = partition(read(DOCS/'context_edges.json'))
    return {'protocol_sha256':digest(DOCS/'PROTOCOL.md'), 'context_sha256':digest(DOCS/'context_edges.json'),
            'source_sha256':digest(DOCS/'sources.json'), 'scope':'same_asset_exploratory',
            'training_scenes':fit.tolist(),'quarantine':parked.tolist(),
            'simple':SIMPLE.tolist(),'hard':HARD.tolist(),'component_by_scene':groups.tolist(),
            'seeds':SEEDS, 'folds':[fold_summary(visible,fit,k,i) for k in SEEDS for i in range(3)]}
