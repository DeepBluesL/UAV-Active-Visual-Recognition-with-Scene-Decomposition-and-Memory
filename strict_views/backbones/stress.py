"""Test the effect of assigning the identical synthetic corruption to either branch or both."""
import argparse
import numpy as np

from .common import MODELS, TEST_LEVELS, OUT, PAPER, bands, identity, read, require, sha
from .data import Study, POLICIES, STARTS, TRUTH, extract, save_or_compare
from .expand import Gather, MAIN, audit
from .five_way import design, distribution, entropy, multiplier
from .metrics import populations, accuracy, compare
from .pooling import Visits
from .replay import Paths
from .verify import dataset

PLACEMENTS = ('verifier', 'upstream', 'both')


def relative_weight(upstream, verifier, scale):
    """Input-only control. The same crop at both inputs always gives a half weight."""
    require(np.all(np.asarray(scale) > 0), 'Expected a positive training scale')
    return np.clip(.5 + (verifier-upstream)/(2*scale), 0., 1.)


def confidence_weight(p, v):
    c = np.maximum(1.-entropy(p)/np.log(5.), 0.)
    d = np.maximum(1.-entropy(distribution(v))/np.log(5.), 0.)
    return np.divide(d, c+d, out=np.full_like(d, .5), where=c+d > 1.e-12)


def data(study, folder):
    meta = read(folder / 'stress_inputs.json')
    path = folder / 'stress_inputs.npz'
    require(meta['sha256'] == sha(path) and meta['plan'] == sha(PAPER / 'STRESS.md')
            and meta['source'] == sha(folder / 'manifest.json')
            and meta['inputs'] == identity('stress_inputs', 'vision', 'proposals')
            and meta['levels'] == list(TEST_LEVELS[1:]) and meta['error'] < 1.e-6,
            'Stress control changed')
    damaged = extract(path, 'prob')
    require(damaged.shape == (6, *study.upstream.shape) and (damaged >= 0).all()
            and np.allclose(damaged.sum(-1), study.valid, atol=2.e-6), 'Visibility changed')
    scale = np.zeros(len(STARTS))
    fold = np.full(len(STARTS), -1)
    for f, record in enumerate(meta['scales']):
        ref = study.fits['r50v2_native']['support'][f'all_train_x{f}']
        require(ref['rows'] == record['rows'] and record['n'] == ref['n'] and record['b'] > 0,
                'Scale uses ineligible training row')
        ix = bands('x', f)[1][STARTS % 605]
        fold[ix], scale[ix] = f, record['b']
    require((fold >= 0).all(), 'Missing test fold')
    return damaged, fold, scale


def predict(prob, logits, qu, qv, fold, scale, valid, fits, gathers):
    """Use one common set of unique visits, since all interventions preserve visibility."""
    p = prob[:, valid].reshape(-1, 5).astype(float)
    u = np.log(np.maximum(p, 1.e-12))
    v = np.tile(logits[valid], (3, 1)).astype(float)
    w = relative_weight(qu[valid].astype(float), qv[valid].astype(float), scale[valid])
    weights = np.tile(w, 3)
    conf = confidence_weight(p, v)
    ix = np.flatnonzero(p.argmax(1) != v.argmax(1))
    x, _ = design(p[ix], u[ix], v[ix], np.tile(qv[valid], 3)[ix])
    owner = np.tile(fold[valid], 3)[ix]
    learned = np.full(len(p), .5)
    for f in range(3):
        take = owner == f
        r = multiplier(fits[f]['models']['quality'], x[take])
        learned[ix[take]] = 1. - 1. / (1. + r)

    def blend(weight):
        return u * (1.-weight[:, None]) + v * weight[:, None]

    cells = [{} for g in gathers]
    source = np.zeros_like(prob, dtype=float)
    for tag, arr in dict(mean_upstream=p, log_upstream=u, open=v, equal=(u+v)/2.,
                         quality=blend(learned), confidence=blend(conf), relative=blend(weights)).items():
        source[:, valid] = arr.reshape(3, -1, 5)
        for key, g in enumerate(gathers):
            cells[key][tag] = (g.decode(source) == TRUTH)[None, None]
    return cells


def summary(hit, sample, full):
    pairs = [('relative','equal'), ('quality','equal'), ('confidence','equal')]
    if full:
        pairs += [('relative','quality'), ('relative','confidence'),
                  ('relative','mean_upstream'), ('relative','open')]
    return dict(accuracy={k: accuracy(z, sample) for k,z in hit.items()},
                delta={a+'_vs_'+b: compare(hit[a], hit[b], sample) for a,b in pairs})


def run(study, folder):
    fits = audit(folder, study)
    damaged, fold, scale = data(study, folder)
    extension = dataset(folder, 'extension')
    samples = populations()
    views = [Visits(Paths(h, study.prob[1], study.pairs)) for h in study.history]
    collectors = [Gather(v) for v in views]
    out = {}
    for i, target in enumerate(MODELS):
        dest = out[target] = {}
        for name in MODELS:
            main = (target, name) == ('swin', 'convnext')
            gathers = collectors if main else collectors[:1]
            models = [fits[f'{name}_x{f}'] for f in range(3)]
            records = dest[name] = {policy: {} for policy in POLICIES[:len(gathers)]}
            for side in PLACEMENTS:
                masks = []
                for level, size in enumerate(TEST_LEVELS):
                    if level == 0 and side != 'verifier':
                        continue
                    up = 0 if side == 'verifier' else level
                    ver = 0 if side == 'upstream' else level
                    p = study.upstream[i] if not up else damaged[up-1, i]
                    z = study.scores[name][0, 0, ver]
                    blocks = predict(p, z, study.q[up], study.q[ver], fold, scale, study.valid,
                                     models, gathers)
                    index = 'clean' if not level else f'{side}_{size}'
                    entries = [(index, blocks)]
                    if level in (5, 6):
                        masks.append(blocks)
                    if level == 6:
                        joined = [{k: np.concatenate([x[j][k] for x in masks]) for k in blocks[j]}
                                  for j in range(len(gathers))]
                        entries.append((side+'_masks', joined))
                    for key, packet in entries:
                        for j, hit in enumerate(packet):
                            policy = POLICIES[j]
                            row = records[policy][key] = {}
                            if side == 'both' or level == 0:
                                require(np.array_equal(hit['equal'], hit['relative']),
                                        'Relative control changed equal-quality decisions')
                            for tag, sample in samples.items():
                                if tag != MAIN and (j or not main):
                                    continue
                                cell = row[tag] = summary(hit, sample, tag == MAIN)
                                mirror = {'clean':'clean', 'verifier_masks':'masks', 'verifier_8':'severe'}
                                if key in mirror:
                                    ref = extension[target][name][policy][tag][mirror[key]]['accuracy']
                                    require(all(val == ref[k] for k, val in cell['accuracy'].items() if k in ref),
                                            'Overlapping conditions changed decisions')
        print('three placements checked for', target, flush=True)
    out['relative_weights'] = shares(study, scale, samples)
    return out


def shares(study, scale, samples):
    out = {}
    for tag, sample in samples.items():
        # One count per visible crop, independent of how often it was visited.
        keep = sample.mask[0] & study.valid
        block = out[tag] = {}
        for i, size in enumerate(TEST_LEVELS):
            w = relative_weight(study.q[0, keep].astype(float),
                                study.q[i, keep].astype(float), scale[keep])
            block[str(size)] = dict(n=len(w), mean=float(w.mean()), upstream=int((w == 0).sum()),
                                    verifier=int((w == 1).sum()))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local', action='store_true')
    local = parser.parse_args().local
    save_or_compare(run(Study(local), OUT if local else PAPER), 'stress', local)
