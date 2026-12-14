"""Nested candidate sets and cross-classifier five-way fusion on identical paths."""
import argparse
import numpy as np

from ..adaptive_fusion import GRID, PENALTY
from .common import MODELS, PAPER, OUT, identity, bands, read, sha, require
from .data import Study, STARTS, TRUTH, POLICIES, save_or_compare
from .five_way import DESIGNS, VARIABLES, fuse
from .metrics import accuracy, compare, populations, take
from .replay import Paths
from .pooling import Visits, hit_array
from .verify import dataset

LEVELS = (0, 5, 6, 4)
TESTS = dict(clean=[0], masks=[1, 2], severe=[3])
MAIN = 'hard_no_hatch'


def audit(folder, study):
    log = read(folder / 'five_fits.json')
    require(log['inputs'] == identity('fit_five', 'five_way', 'train')
            and log['plan'] == sha(PAPER / 'EXTENSION.md') and log['source'] == '18'
            and log['fits'] == sha(folder / 'fits.json') and log['fields'] == list(VARIABLES)
            and log['penalty'] == PENALTY and len(log['models']) == 12
            and log['grid'] == [float(w) if np.isfinite(w) else 'V' for w in GRID],
            'Changed five-way experiment')
    for name in MODELS:
        for f in range(3):
            m = log['models'][f'{name}_x{f}']
            ref = study.fits[name + '_native']['support'][f'all_train_x{f}']
            require(m['rows'] == ref['rows'] and m['n'] == 9 * ref['n']
                    and 0 < m['wins'] < m['informative'] <= m['different'] <= m['n']
                    and np.allclose(m['nested'], ref['nested'], atol=1.e-6, rtol=0)
                    and m['fixed'] == log['grid'][np.argmax(m['grid_correct'])]
                    and all(len(m['models'][k]['coef']) == n+1 for k, n in DESIGNS.items()),
                    'Invalid five-way training record')
    return log['models']


def union_rank(path, visits):
    """Minimum rank per class over actual visits. Six denotes an empty set."""
    order = np.argsort(-path.prob, axis=-1, kind='stable')
    ranks = np.argsort(order, axis=-1).astype(np.int8) + 1
    ranks = ranks[np.arange(3)[:, None, None], visits.ids]
    best = np.where(visits.valid[..., None], ranks, 6).min(2)
    require(np.array_equal(best == 1, visits.proposed) and
            np.array_equal((best <= 5).all(2), visits.mask), 'Inconsistent nested candidates')
    return best


def candidate_table(scores, visits, rank, sample):
    mean = visits.mean(scores[visits.ids])
    union = [rank <= k for k in range(1, 6)]
    hit = [hit_array(visits.decide(np.where(allowed, mean, -np.inf))) for allowed in union]
    table = {}
    previous = np.zeros_like(visits.mask)
    for i, (allowed, correct) in enumerate(zip(union, hit)):
        has = allowed[:, np.arange(len(TRUTH)), TRUTH]
        require(not (correct & ~has).any() and not (previous & ~has).any()
                and not (hit[-1] & ~correct & has).any(), 'Candidate ranking mismatch')
        table[str(i+1)] = dict(
            mean_size=float(allowed.sum(2)[sample.mask].mean()),
            available=int(has[sample.mask].sum()), coverage=float(100*has[sample.mask].mean()),
            accuracy=accuracy(correct, sample), vs_one=compare(correct, hit[0], sample),
            vs_five=compare(correct, hit[-1], sample))
        previous = has
    return table


class Gather:
    """Sum only distinct visible visits. The score tensor has one row per target seed/view."""
    def __init__(self, v):
        self.v = v
        self.steps = []
        for j in range(v.valid.shape[2]):
            t, i = np.nonzero(v.valid[:, :, j])
            self.steps.append((t, i, v.ids[t, i, j]))

    def decode(self, scores):
        total = np.zeros((*self.v.mask.shape, 5))
        for t, i, src in self.steps:
            total[t, i] += scores[t, src]
        return self.v.decide(total / np.maximum(1, self.v.count)[..., None])


def predictions(study, prob, name, models, gather):
    out = [{} for g in gather]
    for level in LEVELS:
        arrays = {}
        for f in range(3):
            ids = np.flatnonzero(study.valid & bands('x', f)[1][STARTS % 605])
            p = prob[:, ids].reshape(-1, 5)
            v = study.scores[name][0, 0, level, ids]
            z = fuse(p, np.tile(v, (3, 1)), np.tile(study.q[level, ids], 3), models[f'{name}_x{f}'])
            for k, values in z.items():
                if k not in arrays:
                    arrays[k] = np.zeros_like(prob, dtype=float)
                arrays[k][:, ids] = values.reshape(3, -1, 5)
        for g, block in zip(gather, out):
            for k, x in arrays.items():
                block.setdefault(k, []).append(g.decode(x) == TRUTH)
            block.setdefault('mean_upstream', []).append(g.v.up == TRUTH)
    return [{k: np.stack(y)[:, None] for k, y in block.items()} for block in out]


def summarize(hits, sample, full):
    out = {}
    for key, ix in TESTS.items():
        h = {k: take(z, ix) for k,z in hits.items()}
        tests = [('quality', 'equal'), ('quality', 'fixed'), ('equal', 'open'),
                 ('equal', 'mean_upstream'), ('equal', 'log_upstream')]
        if full:
            tests += [('quality', 'intercept'), ('quality', 'strengths'), ('quality', 'disagreement'),
                      ('disagreement', 'strengths'), ('fixed', 'equal')]
        out[key] = dict(accuracy={k: accuracy(y, sample) for k,y in h.items()},
                        delta={a + '_vs_' + b: compare(h[a], h[b], sample,
                               detail=full and a == 'quality' and b == 'equal') for a, b in tests})
    return out


def run(study, folder):
    models = audit(folder, study)
    samples = populations()
    ref = dataset(folder, 'crossed')
    out = {}
    for target, prob in [('r50', study.prob[1]), *zip(MODELS, study.upstream)]:
        recipe = 'historical' if target == 'r50' else 'common'
        records = out[target] = {}
        paths = [Paths(h, prob, study.pairs) for h in study.history]
        visits = [Visits(p) for p in paths]
        rank = union_rank(paths[0], visits[0])
        gather = [Gather(v) for v in visits]
        for name in MODELS:
            cells = records[name] = {}
            scores = study.scores[name][0, 0, 0]
            width = cells['top_k'] = candidate_table(scores, visits[0], rank, samples[MAIN])
            anchor = ref[recipe][target]['active18'][MAIN][name]['pool']
            require(width['1']['accuracy'] == anchor['accuracy']['restricted']
                    and width['5']['accuracy'] == anchor['accuracy']['open']
                    and width['5']['vs_one']['rescued'] == anchor['rescued_outside']
                    and width['5']['vs_one']['harmed'] == anchor['harmed_inside'],
                    'Endpoints do not reproduce the clean decision-space contrast')
            for k, hit in enumerate(predictions(study, prob, name, models, gather)):
                policy = POLICIES[k]
                block = cells[policy] = {}
                for tag, sample in samples.items():
                    if k and tag != MAIN:
                        continue
                    row = block[tag] = summarize(hit, sample, not k and tag == MAIN)
                    clean = row['clean']['accuracy']
                    expected = ref[recipe][target][policy][tag][name]['pool']['accuracy']
                    require(clean['equal'] == expected['combined'] and clean['open'] == expected['open'],
                            'Inconsistent pooled logits')
        print('width and transfer checked for', target, flush=True)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local', action='store_true')
    local = parser.parse_args().local
    save_or_compare(run(Study(local), OUT if local else PAPER), 'extension', local)
