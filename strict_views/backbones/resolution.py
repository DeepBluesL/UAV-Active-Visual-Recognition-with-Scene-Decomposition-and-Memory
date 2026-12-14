"""Cross the ridge fit with its temperature to isolate the effects of detail augmentation."""
import argparse
import numpy as np

from .common import (OUT, PAPER, MODELS, TRAIN_LEVELS, TEST_LEVELS, identity, require, sha, read)
from .data import Study, extract, TRUTH, save_or_compare
from .expand import MAIN, Gather
from .metrics import accuracy, compare, populations
from .pooling import Visits, hit_array
from .replay import Paths
from .stress import data, PLACEMENTS
from .verify import dataset


def load(study, folder, fold):
    fit = read(folder / 'resolution_fits.json')
    meta = read(folder / 'resolution_scores.json')
    require(fit['inputs'] == identity('resolution_fit', 'train')
            and fit['plan'] == sha(PAPER / 'RESOLUTION.md')
            and fit['fits'] == sha(folder / 'fits.json')
            and fit['levels'] == list(TRAIN_LEVELS)
            and fit['heads'] == sha(folder / 'resolution_heads.npz')
            and meta['fits'] == sha(folder / 'resolution_fits.json')
            and meta['inputs'] == sha(folder / 'manifest.json')
            and meta['sha256'] == sha(folder / 'resolution_scores.npz'), 'Changed resolution fits')
    ratio = {}
    for name in MODELS:
        value = []
        for f in range(3):
            orig = study.fits[name + '_native']['support'][f'all_train_x{f}']
            new = fit['models'][f'{name}_x{f}']
            require(all(orig[k] == new[k] for k in ('rows', 'groups', 'n', 'classes'))
                    and new['inverse_temperature'] > 0, 'Training rows or groups differ')
            value.append(new['inverse_temperature'] / orig['inverse_temperature'])
        ratio[name] = np.asarray(value)[fold, None]
    z = extract(folder / 'resolution_scores.npz', 'scores')
    require(z.shape == (4, 7, len(TRUTH), 5) and np.isfinite(z).all()
            and np.all((z != 0).any(-1) == study.valid), 'Resolution support changed')
    return z, ratio


def evaluate(gather, prob, old, new, ratio):
    u = np.log(np.maximum(prob.astype(float), 1.e-12))
    shape = u.shape
    predictions = dict(original=gather.decode(u+old), augmented=gather.decode(u+new),
                       head_only=gather.decode(u+new/ratio), temperature_only=gather.decode(u+old*ratio),
                       verifier_original=gather.decode(np.broadcast_to(old, shape)),
                       verifier_augmented=gather.decode(np.broadcast_to(new, shape)))
    return {k: hit_array(v) for k, v in predictions.items()}


def summarize(hit, sample, full):
    tests = [('augmented', 'original'), ('verifier_augmented', 'verifier_original')]
    if full:
        tests += [('head_only', 'original'), ('temperature_only', 'original'),
                  ('augmented', 'head_only'), ('augmented', 'verifier_augmented')]
    return dict(accuracy={k: accuracy(x, sample) for k, x in hit.items()},
                delta={a+'_vs_'+b: compare(hit[a], hit[b], sample,
                       detail=full and a == 'augmented' and b == 'original') for a, b in tests})


def run(study, folder):
    damage, fold, _ = data(study, folder)
    scores, ratio = load(study, folder, fold)
    reference = dataset(folder, 'stress')
    gather = Gather(Visits(Paths(study.history[0], study.prob[1], study.pairs)))
    samples = populations()
    out = {}
    for i, target in enumerate(MODELS):
        dest = out[target] = {}
        for j, name in enumerate(MODELS):
            main = (target, name) == ('swin', 'convnext')
            block = dest[name] = {}
            for side in (PLACEMENTS if main else ('both',)):
                for r, size in enumerate(TEST_LEVELS):
                    if not r and 'clean' in block:
                        continue
                    up, ver = (0 if side == 'verifier' else r), (0 if side == 'upstream' else r)
                    p = damage[up-1, i] if up else study.upstream[i]
                    hit = evaluate(gather, p, study.scores[name][0, 0, ver], scores[j, ver], ratio[name])
                    key = f'{side}_{size}' if r else 'clean'
                    cell = block[key] = {}
                    for tag, sample in samples.items():
                        item = cell[tag] = summarize(hit, sample, tag == MAIN)
                        if main or tag == MAIN:
                            ref = reference[target][name]['active18'][key][tag]['accuracy']
                            require(item['accuracy']['original'] == ref['equal'] and
                                    item['accuracy']['verifier_original'] == ref['open'],
                                    'Different pre-augmentation baseline')
        print(target, 'calibration and ridge crosses checked', flush=True)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local', action='store_true')
    local = parser.parse_args().local
    save_or_compare(run(Study(local), OUT if local else PAPER), 'resolution', local)
