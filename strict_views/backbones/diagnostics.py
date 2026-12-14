"""Decompose view accumulation and upstream recipe effects with fixed trajectories."""
import argparse
import numpy as np

from ..conflicts import memory_at
from ..rq4_replay import simulate
from .common import MODELS, PAPER, OUT, require
from .crossed import additional, match
from .data import POLICIES, Study, TRUTH, save_or_compare
from .metrics import SETS, populations, accuracy, compare, take
from .pooling import Visits, hit_array
from .replay import Paths, votes


def accumulate(v, scores):
    """Controls use exactly the same unique visible observations as the full mean."""
    r = np.arange(3)[:, None]
    c = np.arange(v.count.shape[1])
    first = v.valid.argmax(2)
    out = {}
    for level in scores:
        z = level[v.ids]
        pred = v.pool(level)
        pred['first'] = v.decide(z[r, c, first])
        pred['initial'] = np.where(v.valid[:, :, 0], z[:, :, 0].argmax(2), -1)
        omit = v.valid & ((np.arange(z.shape[2]) != v.last[..., None]) | (v.count == 1)[..., None])
        pred['prefix'] = v.decide(np.where(omit[..., None], z, 0).sum(2, dtype=float))
        for key, labels in pred.items():
            require(np.all(labels[~v.mask] == -1), 'Predicted an unobserved label')
            if key in ('first', 'last_verifier', 'prefix'):
                require(np.array_equal(labels[v.count <= 1], pred['open'][v.count <= 1]),
                        'A single observation cannot benefit from averaging')
            out.setdefault(key, []).append((labels == TRUTH)[None])
    return {k: np.stack(x) for k, x in out.items()}


def view_effects(hit, v, sample, full):
    result = {}
    for key, levels in SETS.items():
        h = {k: take(x, levels) for k, x in hit.items()}
        effects = {k: compare(h['open'], h[k], sample) for k in ('initial', 'first', 'prefix',
                                                                 'last_verifier', 'restricted')}
        recovered = compare(h['first'], h['initial'], sample)
        require(recovered['harmed'] == 0 and
                abs(recovered['pct'] + effects['first']['pct'] - effects['initial']['pct']) < 1.e-8,
                'First visibility does not telescope')
        row = dict(accuracy={k: accuracy(x, sample) for k, x in h.items()},
                   open_minus=effects, first_vs_initial=recovered)
        result[key] = row
        if full and key in ('clean', 'masks'):
            row['strata'] = {}
            for tag, mask in dict(singleton=v.count == 1, multiple=v.count >= 2,
                                  two=v.count == 2, three_plus=v.count >= 3,
                                  conflict=v.conflict, no_conflict=~v.conflict).items():
                row['strata'][tag] = dict(
                    n=int((mask & sample.mask).sum()),
                    accuracy={k: accuracy(x, sample, mask) for k, x in h.items()},
                    open_minus={k: compare(h['open'], h[k], sample, mask) for k in
                                ('first', 'prefix', 'last_verifier', 'restricted')})
    return result


def proposal_run(study, target, prob, gates):
    """Trace the source gate and same-family unit across the main path."""
    path = Paths(study.history[0], prob, study.pairs)
    v = Visits(path)
    scores = study.scores[target][0, 0, :1]
    out, events, memory = [], [], []
    for t, (a, b) in enumerate(study.pairs):
        table = votes(a, b, prob[t], gates[t], scores, 0)
        y, e, ops = simulate(table, path.history[t], path.labels[t], path.steps[t],
                             path.step[t], [0])
        out.append(y)
        events.append(e)
        memory.append(np.stack([memory_at(path.history[t], op, path.step[t]) for op in ops[0]]))
    last = np.stack(out, axis=2)
    hit = dict(initial=hit_array(v.initial), latest=hit_array(v.latest),
               mean_upstream=hit_array(v.up), available=v.truth_available()[None, None],
               gate=(last[:1] == TRUTH), unit=(last[2:3] == TRUTH))
    require(not (hit['unit'] & ~hit['available']).any(), 'Proposal support violated')
    return path, hit, np.stack(memory, axis=1), np.stack(events, axis=2)


def mechanism(left, right, sample):
    x, a, mx, ex = left
    y, b, my, ey = right
    both = sample.mask & x.conflict & y.conflict
    same = both & (x.old == y.old) & (x.new == y.new) & (x.step == y.step)
    same_memory = same & (mx == my)
    informative = same_memory & ((x.old == TRUTH) | (x.new == TRUTH))
    pairs = match(x, y, sample)
    pairs['same_view_seed_cells'] = int(same_memory.sum())
    pairs['informative_view_seed_cells'] = int(informative.sum())
    for i, tag in ((0, 'gate'), (2, 'unit')):
        before, after = ex[i, informative], ey[i, informative]
        truth = np.broadcast_to(TRUTH, informative.shape)[informative]
        pairs[tag] = dict(changed=int((before != after).sum()), correct_before=int((before == truth).sum()),
                          correct_after=int((after == truth).sum()))
    delta = {k: compare(b[k], a[k], sample) for k in a}
    row = {}
    present, revised = a['available'][0, 0], b['available'][0, 0]
    d = b['unit'][0].astype(np.int8) - a['unit'][0]
    for tag, mask in dict(shared=present & revised, gained=~present & revised,
                          lost=present & ~revised, absent=~present & ~revised).items():
        keep = mask & sample.mask
        row[tag] = dict(n=int(keep.sum()), net=int(d[:, keep].sum()),
                        contribution_pp=float(100 * d[:, keep].sum() / (3 * sample.mask.sum())))
    require(row['absent']['net'] == 0 and row['gained']['net'] >= 0 and row['lost']['net'] <= 0 and
            abs(sum(r['contribution_pp'] for r in row.values()) - delta['unit']['pct']) < 1.e-8,
            'Invalid coverage decomposition')
    return dict(delta=delta, change=row, conflicts=pairs)


def run(study, folder):
    sample = populations()['hard_no_hatch']
    record = dict(views={}, proposals={})
    for k, policy in enumerate(POLICIES):
        path = Paths(study.history[k], study.prob[1], study.pairs)
        visits = Visits(path)
        block = record['views'][policy] = {}
        block['visits'] = np.bincount(visits.count[sample.mask], minlength=7).tolist()
        for name in MODELS:
            hit = accumulate(visits, study.scores[name][0, 0])
            block[name] = view_effects(hit, visits, sample, k == 0)
        print(policy, 'number of distinct visible views', block['visits'], flush=True)
    baseline = [proposal_run(study, name, study.upstream[i], [g[i] for g in study.transfer])
                for i, name in enumerate(MODELS)]
    for recipe, prob, gates in additional(study, folder):
        block = record['proposals'][recipe] = {}
        for i, name in enumerate(MODELS):
            test = proposal_run(study, name, prob[i], [g[i] for g in gates])
            block[name] = mechanism(baseline[i], test, sample)
    block = record['proposals']['common_vs_v2'] = {}
    for i, name in enumerate(MODELS[1:], 1):
        block[name] = mechanism(baseline[0], baseline[i], sample)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local', action='store_true')
    local = parser.parse_args().local
    save_or_compare(run(Study(local), OUT if local else PAPER), 'diagnostics', local)
