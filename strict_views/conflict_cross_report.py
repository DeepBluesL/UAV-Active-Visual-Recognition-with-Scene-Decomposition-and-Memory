"""Recount transfers. Never treat source replicas as independent test cases."""
import argparse
from pathlib import Path

import numpy as np

from .conflict_report import Sample, selection, training_summary
from .conflicts import OUT, PAPER, STARTS, POLICIES, NAMES, reference
from .protocol import HARD, SIMPLE, LABELS, CLASSES, read, write, digest, require
from .transfer_report import path_scores, selectors


METHODS = ('original', 'joint', 'sort')


def pool(cells, target):
    """[source arch, method, source seed, target seed, start] to within-target means."""
    require(cells.shape[:4] == (2, 3, 3, 3), 'Incorrect transfer axes')
    def diagonal(block):
        return np.stack([block[:, i, i] for i in range(3)], 1)
    a, b = cells[target], cells[1-target]
    same, other = diagonal(a), diagonal(b)
    return {'matched': same, 'within_other': (a.sum(1)-same)/2, 'cross_same': other,
            'cross_other': (b.sum(1)-other)/2, 'cross_all': b.mean(1)}


def accuracy_table(cells, target, sample, truth, events, baselines):
    values = pool(cells, target)
    report = {}
    for setting, row in values.items():
        relative = row-values['matched']
        metrics = {method: {'accuracy': sample.estimate(row[i]),
                            'vs_matched': sample.estimate(relative[i])}
                   for i, method in enumerate(METHODS)}
        for key, delta in [('sort_gain', row[2]-row[0]), ('joint_gain', row[1]-row[0]),
                           ('joint_minus_sort', row[1]-row[2]),
                           ('sort_gap_change', relative[2]-relative[0]),
                           ('joint_gap_change', relative[1]-relative[0])]:
            metrics[key] = sample.estimate(delta)
        report[setting] = metrics
    report['cross_minus_within_other'] = {m: sample.estimate(values['cross_other'][i]-values['within_other'][i])
                                          for i, m in enumerate(METHODS)}
    report['accuracy_grid'] = (100*cells[..., sample.mask[0]].mean(-1)).tolist()
    direct, _, sorted_transfer = values['cross_all']
    net = sorted_transfer-direct
    report['by_asset'] = {name:sample.estimate(net, truth[None, :] == i) for i,name in enumerate(CLASSES)}
    report['without_asset'] = {name:sample.estimate(net, truth[None, :] != i) for i,name in enumerate(CLASSES)}
    report['vs_baseline'] = {name:sample.estimate(sorted_transfer-(baselines[name] == truth))
                             for name in ('confidence', 'latest', 'mean', 'veto_1')}
    report['vs_target_gate'] = sample.estimate(sorted_transfer-values['matched'][0])
    old, new = events['old'], events['new']
    masks = {'new_pickup': new == 1, 'old_pickup': old == 1,
             'neither': (new != 1) & (old != 1) & events['conf'], 'no_conflict': ~events['conf']}
    require(np.all(sum(masks.values()) == 1), 'First-conflict groups must partition starts')
    report['by_first_conflict'] = {name:{'conditional':sample.estimate(net, mask),
                                        'contribution':sample.estimate(net*mask)}
                                   for name,mask in masks.items()}
    return report


def summarize_cross(folder):
    training_summary(folder)
    log = read(folder/'cross.json')
    require(log['sha256'] == digest(folder/'cross.npz') and log['code'] == digest(Path(__file__).with_name('conflict_cross.py'))
            and log['plan'] == digest(PAPER/'TRANSFER.md') and log['training'] == digest(folder/'training.json')
            and log['source'] == digest(folder/'actions.npz') and log['policies'] == list(POLICIES)
            and log['readout'] == list(METHODS) and log['diagonal_verified'], 'Changed crossover')
    with np.load(folder/'actions.npz') as z:
        original = z['ops']
    with np.load(folder/'cross.npz') as z:
        ops = z['ops']
    require(ops.shape == (3, 2, 2, 3, 3, 3, len(STARTS), 5) and ops.dtype == np.int8,
            'Invalid packet layout')
    histories, scores, _ = reference()
    truth = LABELS[STARTS//605]
    samples = {'hard': Sample(HARD), 'simple': Sample(SIMPLE)}
    report = {name: {} for name in samples}
    for k, h in enumerate(histories):
        for j, table in enumerate(scores):
            for source, arch in enumerate(('18','50')):
                cells = [NAMES.index(n) for n in (arch+'_'+arch, 'joint'+arch, 'sort'+arch)]
                for i in range(3):
                    require(np.array_equal(ops[k,j,source,:,i,i], original[k,j,cells,i]),
                            'Same-seed controls differ')
            events = selection(h, table, ops[k,j].reshape(-1, 3, len(STARTS), 5))
            pred = events['final']
            x, q, valid, _ = path_scores(h, table)
            baselines = selectors(x, q, valid, h, original[k,j,:4])
            cells = (pred == truth).reshape(2,3,3,3,len(STARTS)).astype(float)
            for name, sample in samples.items():
                result = accuracy_table(cells, j, sample, truth, events, baselines)
                report[name].setdefault(POLICIES[k], {})['r50' if j else 'r18'] = result
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local', action='store_true')
    args = parser.parse_args()
    result = summarize_cross(OUT if args.local else PAPER)
    if not args.local:
        require(result == read(PAPER/'cross_results.json'), 'Transfer recount differs')
    write(OUT/('cross_results.json' if args.local else 'cross_recount.json'), result)
    print('18 to 50, independent sorting gain:', result['hard']['active18']['r50']['cross_all']['sort_gain'])
