"""Label-free pairing of archived trajectories and single-move controls."""
from itertools import permutations

import numpy as np

from .protocol import ROOT, GRID, TEST, bands, require
from .transfer_metrics import DOC, GATES, sweep
from .transfer_report import load_packet, path_scores
from .path_report import paths

PAPER = ROOT/'docs/conflict_pairs'
OUT = ROOT/'output/conflict_pairs'
NAMES = GATES + ('conflict', 'rest', 'placebo', 'random', 'joint18', 'joint50', 'sort18', 'sort50')
POLICIES = ('active18', 'active50', 'vertical')
STARTS = ((TEST[:, None]-1)*605 + np.arange(605)).ravel()
PERM = np.array(list(permutations(range(5))))


def reference():
    h, scores, original = load_packet(DOC)
    other, extra = paths(DOC, h, scores[1])
    vertical = np.stack([sweep(row[:, 0]) for row in h])
    base = [original[0], extra, original[1]]
    return [h, other, vertical], scores, base


def first_labels(history, q):
    """Return time and ordered labels, also the first valid evidence index."""
    valid = (history >= 0) & (q >= 0)
    first = valid.argmax(-1)
    old = np.take_along_axis(q, first[..., None], axis=-1)[..., 0]
    different = valid & (q != old[..., None])
    conflict = different.any(-1)
    step = different.argmax(-1)
    new = np.take_along_axis(q, step[..., None], axis=-1)[..., 0]
    return tuple(np.where(conflict, z, -1) for z in (first, step, old, new))


def events(h, p):
    _, q, _, conflict = path_scores(h, p)
    data = first_labels(h, q)
    require(np.array_equal(conflict, data[1] > 0), 'First event coverage differs')
    return data


def memory_at(history, operations, step):
    """Absolute ID held before the conflict, including prior same-label updates."""
    index = np.zeros_like(step)
    for i in range(1, history.shape[-1]):
        index = np.where((i < step) & (operations[..., i-1] == 0), i, index)
    return np.take_along_axis(history, index[..., None], axis=-1)[..., 0]


def same_distance(h, visible):
    """Enumerate all visible alternative first steps. No truth or class scores."""
    require(np.all(h[:, :, 0] == STARTS), 'Invalid start order')
    delta = np.abs(GRID[:, None]-GRID[None, :])
    distance = delta.sum(2)
    fold = sum(i*bands('x', i)[1] for i in range(3))
    legal = ((delta > 0).sum(2) == 1) & (distance <= 40) & (fold[:, None] == fold)
    lookup = np.full((605, 5, 6), -1, np.int32)
    for start in range(605):
        for cost in range(1, 5):
            ids = np.flatnonzero(legal[start] & (distance[start] == 10*cost))
            lookup[start, cost, :len(ids)] = ids
    s, r = np.where((h[:, :, 1] >= 0) & visible)
    a, b = h[s, r, 0], h[s, r, 1]
    require(np.all((a//605 == b//605) & legal[a%605, b%605]), 'Bad active move')
    options = lookup[a%605, distance[a%605, b%605]//10]
    ix = r//605*605
    valid = ((options >= 0) & (options != b[:, None]%605)
             & visible[s, ix+b%605, None] & visible[s[:, None], ix[:, None]+options])
    i, j = np.where(valid)
    return s[i], r[i], a[i]//605*605+options[i, j]


def changed_groups(x, y18, y50, seed):
    """Select paired rows within each old and new two-bit correctness pattern."""
    old, new = x[:, 135:140], x[:, 275:280]
    conflict = ((old.sum(1)>0) & (new.sum(1)>0) & (old.argmax(1)!=new.argmax(1)))
    changed = (y18 != y50).any(1)
    target = np.c_[y18, y50].astype(int) @ np.array([8, 4, 2, 1])
    rng = np.random.default_rng(seed)
    placebo = np.zeros(len(old), bool)
    for code in range(16):
        ids = np.flatnonzero((target == code) & changed)
        placebo[rng.choice(ids, int(conflict[ids].sum()), replace=False)] = True
    def histogram(mask):
        return np.bincount(target[mask], minlength=16).tolist()
    require(histogram(conflict & changed) == histogram(placebo), 'Unmatched placebo')
    log = {'rows': len(old), 'conflicts': int(conflict.sum()), 'changed': int(changed.sum()),
           'changed_conflicts': int((conflict & changed).sum()),
           'placebo_overlap': int((conflict & placebo).sum()),
           'all_transitions': histogram(changed), 'conflict_transitions': histogram(conflict & changed),
           'placebo_transitions': histogram(placebo)}
    random = np.zeros(len(old), bool)
    random[rng.choice(np.flatnonzero(changed), int(placebo.sum()), replace=False)] = True
    log['random_overlap'] = int((conflict & random).sum())
    log['random_transitions'] = histogram(random)
    return (conflict, ~conflict, placebo, random), log
