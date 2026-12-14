"""Audit the archived score packets and reconstruct paired inputs without PyTorch."""
import gzip
import json
import numpy as np

from ..adaptive_fusion import PAPER as BASE
from ..fusion_fit import audit, identity as previous
from ..fusion_quality import load_quality
from ..fusion_nested import load_nested
from ..rq4 import STARTS, POLICIES, REGIMES, PAPER as RQ4, pairs, reference
from ..rq4_replay import load
from .common import (MODELS, SCALES, TEST_LEVELS, CHECKPOINTS, OUT, PAPER, TEST, SEEDS,
                     bands, cohort, indices, index_digest, identity, LABELS, sha, read, require)

N = len(STARTS)
TRUTH = LABELS[STARTS//605]
LEVELS = len(TEST_LEVELS)
DIRECTIONS = ('50to18','18to50')


def extract(path,key):
    with np.load(path,allow_pickle=False) as z:
        return z[key]


def check_estimate(actual, expected, path):
    """Only floating reductions may round differently between NumPy versions."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), f'Fields differ at {path}')
        for key, value in expected.items():
            check_estimate(actual[key], value, f'{path}/{key}')
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), f'Length differs at {path}')
        for i, (x, y) in enumerate(zip(actual, expected)):
            check_estimate(x, y, f'{path}/{i}')
    elif isinstance(expected, float):
        require(isinstance(actual, (float, np.floating)) and abs(actual - expected) <= 1.e-10,
                f'Estimate differs at {path}: {actual} vs {expected}')
    else:
        require(type(actual) is type(expected) and actual == expected,
                f'Exact value differs at {path}: {actual} vs {expected}')


def save_or_compare(record,key,local):
    path = (OUT if local else PAPER)/(key+'.json.gz')
    if local:
        raw = json.dumps(record,allow_nan=False,separators=(',',':')).encode()
        path.write_bytes(gzip.compress(raw,compresslevel=6,mtime=0))
    else:
        with gzip.open(path,'rt',encoding='utf8') as file:
            check_estimate(record, json.load(file), key)


def verify_training(folder):
    fits = read(folder/'fits.json')
    train,groups = cohort()
    proposal = read(folder/'classifiers.json')
    parent = read(BASE/'fits.json')
    previous_support = read(PAPER.parent/'reliable_gate/fits.json')['support']
    audit(parent['oof'])
    require(parent['source']==previous() and fits['inputs']==identity('embed','vision','train')
            and proposal['inputs']==identity('vision','proposals')
            and fits['heads']==sha(folder/'heads.npz') and len(proposal['fits'])==36
            and len(fits['models'])==len(MODELS)*len(SCALES),'Training identity changed')
    source = read(folder/'proposal_log.json')
    require(source['source']==sha(folder/'classifiers.json')
            and source['sha256']==sha(folder/'proposals.npz'),'Proposals not paired with training')
    for name in MODELS:
        for f in range(3):
            allowed,held = bands('x',f)
            for seed in SEEDS:
                r = proposal['fits'][f'{name}_x{f}_{seed}']
                sig = r['signature']
                require(sig['rows']==index_digest(np.tile(allowed,5)) and sig['fold']==f
                        and sig['seed']==seed and sig['weights']==CHECKPOINTS[name][1]
                        and len(r['loss'])==8 and np.isfinite(r['loss']).all(),
                        'Bad proposal fit')
        for scale in SCALES:
            record = fits['models'][name+'_'+scale]
            cfg = record['embedding']['signature']
            require(len(record['routers'])==36 and cfg['name']==name
                    and cfg['weights']==CHECKPOINTS[name][1]
                    and cfg['inputs']==identity('vision','embed'),'Wrong encoder')
            for omit,mode in enumerate(REGIMES):
                scenes = train[LABELS[train-1]!=0] if omit else train
                for f in range(3):
                    key = f'{mode}_x{f}'
                    support = record['support'][key]
                    permitted = indices(scenes,bands('x',f)[0])
                    require(support['classes']==list(range(omit,5)) and
                            not np.isin(permitted//605+1,TEST).any() and
                            not np.isin(groups[scenes-1],groups[TEST-1]).any() and
                            support['groups']==[np.unique(groups[np.array(s['valid'])-1]).tolist()
                                for s in parent['oof']['folds'][key]['splits']] and
                            support['inverse_temperature']>0 and np.all(np.array(support['nested'])>0),
                            'Invalid support or calibration')
                    ref = previous_support[key]
                    require(support['rows']==ref['row_digest'] and support['n']==ref['n'],
                            'Changed ridge population')
    return fits['models']


class Study:
    def __init__(self,local=False):
        folder = OUT if local else PAPER
        meta = read(folder/'manifest.json')
        require(meta['inputs']==identity('train','vision','embed','proposals','packet')
                and meta['models']==list(MODELS) and meta['levels']==list(TEST_LEVELS)
                and meta['gate_error']<1.e-5 and len(meta['files'])==len(MODELS)+6
                and all(sha(folder/file)==digest for file,digest in meta['files'].items()),
                'Backbone archive failed provenance checks')
        self.history,self.prob,_ = reference()
        self.pairs = [pairs(self.history,t) for t in range(3)]
        legacy,_,_,self.gates,self.prev,_ = load(RQ4)
        self.q,_ = load_quality(BASE)
        self.v1 = legacy
        self.v1fits = load_nested(BASE)
        valid = self.prob[0][0].sum(-1)>0
        self.fits = verify_training(folder)
        self.scores = {}
        for name in MODELS:
            for scale in SCALES:
                record = meta['held'][name][scale]
                require(record['signature']['fits']==meta['files']['fits.json']
                        and record['signature']['weights']==CHECKPOINTS[name][1]
                        and record['signature']['levels']==list(TEST_LEVELS)
                        and record['n']==valid.sum(),'Stale features')
            z = extract(folder/(name+'.npz'),'scores')
            require(z.shape==(2,2,LEVELS,N,5) and np.isfinite(z).all()
                    and np.all((z!=0).any(-1)==valid) and not z[:,1,:,:,0].any(),
                    'Held score rows changed')
            self.scores[name] = z
        self.upstream = extract(folder/'proposals.npz','prob')
        require(self.upstream.shape==(len(MODELS),3,N,5) and np.all(self.upstream>=0)
                and np.allclose(self.upstream.sum(-1),valid,atol=2e-6)
                and all(np.all((p.sum(-1)>0)==valid) for p in self.prob),'Bad visibility')
        with np.load(folder/'gates.npz',allow_pickle=False) as z:
            self.transfer = [z[f'g{t}'] for t in range(3)]
        for t,gate in enumerate(self.transfer):
            require(gate.shape==(len(MODELS),3,len(self.pairs[t][0]),2)
                    and np.isfinite(gate).all(),'Bad transferred gate')
        self.valid = valid
