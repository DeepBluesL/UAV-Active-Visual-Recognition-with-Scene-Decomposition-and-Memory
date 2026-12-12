"""Independent of training dependencies. Recalculate cohort, target and transfer contrasts."""
import argparse
from pathlib import Path

import numpy as np

from .protocol import (ROOT, DOCS, HARD, SIMPLE, TEST, LABELS, CLASSES, components,
                       read, write, digest, require)
from .conflicts import (PAPER, OUT, NAMES, POLICIES, STARTS, PERM, reference,
                        same_distance, first_labels, memory_at)
from .transfer_metrics import DOC, TASKS
from .transfer_report import path_scores


class Sample:
    """Keep the paired seeds, trajectories and classifiers within each background."""
    def __init__(self, scenes):
        components_all = components(read(DOCS/'context_edges.json'))
        groups, self.group = np.unique(components_all[scenes-1], return_inverse=True)
        self.select = np.isin(TEST, scenes)
        self.mask = np.broadcast_to(np.repeat(self.select, 605), (3, len(STARTS)))
        n = len(groups)
        self.draw = np.random.default_rng(20261212).multinomial(n, np.full(n, 1/n), 10000)
        self.n = n

    def by_seed(self, x):
        return x.reshape(3, len(TEST), 605)[:, self.select].sum(2, dtype=np.float64)

    def estimate(self, x, mask=None):
        """Mean x in percentage units, including paired signed differences."""
        mask = self.mask if mask is None else mask & self.mask
        num = self.by_seed(np.where(mask, x, 0.))
        den = self.by_seed(mask)
        def bootstrap(z):
            group = np.bincount(self.group, weights=z.sum(0), minlength=self.n)
            return np.einsum('ij,j->i', self.draw, group)
        a, b = bootstrap(num), bootstrap(den)
        ok = b > 0
        value = 100*num.sum()/den.sum() if den.sum() else None
        rates = [float(100*i/j) if j else None for i, j in zip(num.sum(1), den.sum(1))]
        interval = np.quantile(100*a[ok]/b[ok], [.025, .975]).tolist() if ok.any() else None
        return {'n': int(den.sum()), 'pct': value, 'by_seed': rates, 'ci': interval,
                'draws': int(ok.sum())}


def training_summary(folder):
    manifest = read(folder/'training.json')
    log = read(folder/'replay.json')
    require(log['sha256'] == digest(folder/'actions.npz') and
            log['training'] == digest(folder/'training.json') and
            log['script'] == digest(Path(__file__).with_name('conflict_replay.py')) and
            log['original_decisions_equal'] and log['canonical_inputs_invariant']
            and log['policy_order'] == list(POLICIES), 'Changed replay packet')
    require(all(digest(ROOT/k) == v for k, v in manifest['source'].items()) and
            all(digest(DOC/k) == v for k, v in log['reference'].items()) and
            manifest['gates'] == list(NAMES), 'Changed source')
    ref = read(DOC/'fits.json')['fits']
    counts = manifest['fits']
    require(set(counts) == {f'x{f}_{seed}' for seed, f in TASKS}, 'Missing fold')
    for key, row in counts.items():
        require(row['max_control_error'] == 0 and row['changed'] == ref[key]['targets_changed']
                and row['rows'] == ref[key]['target_rows'] and
                row['conflict_transitions'] == row['placebo_transitions'] and
                sum(row['random_transitions']) == sum(row['conflict_transitions']) == row['changed_conflicts']
                and sum(row['all_transitions']) == row['changed'], 'Different training populations')
    return {k: sum(row[k] for row in counts.values()) for k in
            ('rows', 'conflicts', 'changed', 'changed_conflicts', 'placebo_overlap', 'random_overlap')}


def selection(h, table, ops):
    """Replay every gate and the fixed rule, including forced memory operations."""
    x, q, valid, conflict = path_scores(h, table)
    require(np.all((x == x.max(-1, keepdims=True)).sum(-1)[valid] == 1),
            'Ambiguous top label in a score-channel permutation')
    first, t, old, new = first_labels(h, q)
    require(np.array_equal(conflict, t > 0) and np.isin(ops, [-1, 0, 1]).all(), 'Missing actions')
    final = np.broadcast_to(q[:, :, 0], ops.shape[:-1]).copy()
    rule = q[:, :, 0].copy()
    for i in range(1, 6):
        op = ops[..., i-1]
        legal, candidate = valid[..., i], q[..., i]
        require(np.all((op == -1) == (h[..., i] < 0)) and not np.any((op == 0) & ~legal)
                and not np.any((op == 1) & legal & (final < 0)), 'Invalid motion or override')
        final = np.where(op == 0, candidate, final)
        rule = np.where(legal & ((rule < 0) | (candidate != 1)), candidate, rule)
    held = np.take_along_axis(ops, np.maximum(t-1, 0)[None, ..., None], -1)[..., 0]
    require(np.all((final == rule) | conflict), 'Disagreement without conflict')
    return dict(first=first, t=t, old=old, new=new, conf=conflict, keep=held, final=final, rule=rule)


def channel_counts(packed, old, new):
    """For every class, contrast 24 new-top and 24 old-top permutations."""
    action = np.unpackbits(packed, axis=2)
    require(action.shape == (4, len(old), 120), 'Invalid permutation count')
    result = []
    for k in range(5):
        target = PERM[:, k]
        sign = (new[:, None] == target).astype(np.int8) - (old[:, None] == target)
        result.append(np.einsum('gij,ij->gi', action, sign, dtype=np.int16))
    require(np.all(np.sum(result, axis=0) == 0), 'Channel contrasts do not sum to zero')
    return np.stack(result)


def recover(h, table, ops, packet, key, match, exceptions):
    z = selection(h, table, ops)
    conf, t = z['conf'], z['t']
    a = np.full_like(z['keep'], -1)
    a[:, conf] = packet[key+'_anchor']
    raw = packet[key+'_probe']
    require(np.isin(a[:, conf], [0, 1]).all() and
            np.array_equal(raw[:, :, 0] >> 7, a[:4, conf]), 'Incorrect anchor identity')
    anchor_id = np.take_along_axis(h, np.maximum(z['first'], 0)[..., None], -1)[..., 0]
    for i in range(len(NAMES)):
        memory = memory_at(h, ops[i], t)
        same = conf & (anchor_id == memory)
        for s, r in np.argwhere(same & (a[i] != z['keep'][i])):
            row = exceptions.pop((key, i, int(s), int(STARTS[r])), None)
            require(row is not None and row['step'] == t[s, r] and
                    max(map(abs, row['margins'])) < 1e-5 and
                    [int(v < 0) for v in row['margins']] == [z['keep'][i, s, r], a[i, s, r]],
                    'Unverified numerical discrepancy')
        if i == match:
            z['memory'] = memory
            z['replaced'] = conf & ~same
    z['anchor'] = a
    z['sensitivity'] = channel_counts(raw, z['old'][conf], z['new'][conf])
    return z


def event_table(z, m, group, truth):
    valid = group.mask & z['conf']
    old, new, op = z['old'], z['new'], z['keep'][m]
    def matrix(mask):
        pair = 5*old[mask] + new[mask]
        return np.bincount(pair, minlength=25).reshape(5, 5).tolist()
    outcome = {'pairs': matrix(valid), 'retained': matrix(valid & (op == 1)),
               'previous_updates': int((valid & z['replaced']).sum())}
    for key, cohort in [('all', valid), ('new_pickup', valid & (new == 1)),
                        ('old_pickup', valid & (old == 1)), ('neither', valid & (new != 1) & (old != 1))]:
        outcome[key] = {'n': int(cohort.sum()), 'keep': int((cohort & (op == 1)).sum()),
                        'old_correct': int((cohort & (old == truth)).sum()),
                        'new_correct': int((cohort & (new == truth)).sum()),
                        'gate_correct': int((cohort & (np.where(op == 1, old, new) == truth)).sum()),
                        'retain_rate': group.estimate(op, cohort),
                        'new_minus_old_correct': group.estimate(
                            (new == truth).astype(float) - (old == truth), cohort)}
    return outcome


def paired_conflicts(left, right, group):
    common = left['conf'] & right['conf']
    time = left['t'] == right['t']
    pair = (left['old'] == right['old']) & (left['new'] == right['new'])
    exact = common & time & pair
    cohorts = {'only18': left['conf'] & ~common, 'only50': right['conf'] & ~common,
               'both': common, 'different_step': common & ~time, 'same_step_different_pair': common & time & ~pair,
               'same_step_pair': exact, 'same_step_pair_memory': exact & (left['memory'] == right['memory'])}
    result = {}
    for name, mask in cohorts.items():
        m = mask & group.mask
        row = {'n': int(m.sum()), 'seeds': m.sum(1).tolist()}
        for tag, z, idx in [('18', left, 0), ('50', right, 3)]:
            if name.startswith('only') and name != 'only'+tag:
                continue
            row['match'+tag] = int((m & (z['keep'][idx] == (z['new'] == 1))).sum())
            row['terminal_match'+tag] = int((m & (z['final'][idx] == z['rule'])).sum())
        if not name.startswith('only'):
            row['terminal_gap'] = group.estimate(
                (right['final'][3] == right['rule']).astype(float) - (left['final'][0] == left['rule']), m)
            row['first_gap'] = group.estimate(
                (right['keep'][3] == (right['new'] == 1)).astype(float) -
                (left['keep'][0] == (left['new'] == 1)), m)
        if name.startswith('same_step_pair'):
            row['decision_change'] = group.estimate(left['keep'][0] != right['keep'][3], m)
            row['anchor_change'] = group.estimate(left['anchor'][0] != right['anchor'][3], m)
        result[name] = row
    result['same_fraction'] = group.estimate(exact, common)
    return result


def intervention(z, group, truth):
    """Cross C and R training-target replacement while keeping R50 test scores fixed."""
    conf, new = z['conf'], z['new']
    measures = {'incoming_pickup': (z['keep'], new == 1),
                'incoming_pickup_anchor': (z['anchor'], new == 1),
                'incoming_other': (z['keep'], conf & (new != 1)),
                'first_rule_match': (z['keep'] == (new == 1), conf),
                'terminal_rule_match': (z['final'] == z['rule'], conf),
                'accuracy': (z['final'] == truth, group.mask)}
    output = {}
    for name, (values, mask) in measures.items():
        a, d, b, c, placebo, random = values[2:8].astype(float)
        effects = {'base': a, 'C_only': b, 'R_only': c, 'all': d,
                   'transition_matched': placebo, 'count_matched': random,
                   'C_only_minus_transition': b-placebo, 'C_only_minus_count': b-random,
                   'C_effect': ((b-a)+(d-c))/2, 'R_effect': ((c-a)+(d-b))/2,
                   'interaction': d-b-c+a, 'total': d-a}
        output[name] = {key: group.estimate(val, mask) for key, val in effects.items()}
    return output


def behavior(z, group, match, truth):
    conf = z['conf']
    acc = (z['final'] == truth).astype(float)
    table = {}
    for i, name in enumerate(NAMES):
        if 4 <= i < 8:
            continue
        row = {'accuracy': group.estimate(acc[i]),
               'vs_matched': group.estimate(acc[i] - acc[match]),
               'agreement': group.estimate(z['final'][i] == z['rule'], conf),
               'retain_pickup': group.estimate(z['keep'][i], z['new'] == 1)}
        if i < 4:
            effects = {}
            for k, label in enumerate(CLASSES):
                effect = np.zeros(conf.shape, float)
                effect[conf] = z['sensitivity'][k, i]/24
                effects[label] = group.estimate(effect, conf)
            row['channel'] = effects
        table[name] = row
    # At fixed training inputs, vary only the correctness targets.
    for i in (0, 2):
        effect = np.zeros(conf.shape, float)
        effect[conf] = (z['sensitivity'][1, i+1] - z['sensitivity'][1, i])/24
        table['pickup_target_effect_'+NAMES[i].split('_')[0]] = group.estimate(effect, conf)
    a,b,c,d = z['sensitivity'][1]
    effect[conf] = (d-c-b+a)/24
    table['pickup_interaction'] = group.estimate(effect, conf)
    natural = z['anchor'].astype(float)
    table['natural_anchor_interaction'] = group.estimate(
        natural[3]-natural[2]-natural[1]+natural[0], z['new']==1)
    source = '50' if match == 0 else '18'
    other = 3-match
    for control in ('joint', 'sort'):
        c = NAMES.index(control+source)
        table[control+'_transfer_minus_original_transfer'] = group.estimate(acc[c]-acc[other])
    return table

def movement(h, scores, ops, packet, group, truth):
    s, r, v = same_distance(h, scores[0].sum(-1)>0)
    require(np.array_equal(packet['alt_rows'], np.stack((s, r, v))), 'Alternative path mismatch')
    alt = packet['alternative']
    require(alt.shape == (2, len(s)) and np.isin(alt, [0, 1]).all(), 'Missing alternative')
    counts = np.zeros(h.shape[:2], int)
    np.add.at(counts, (s, r), 1)
    ok = counts > 0
    def reduce(x):
        result = np.zeros_like(counts, float)
        np.add.at(result, (s, r), x)
        return result/np.maximum(counts, 1)
    result = {'eligible': int((ok & group.mask).sum()), 'alternatives': int(counts[group.mask].sum()),
              'moved': int(((h[..., 1] >= 0) & group.mask).sum())}
    for j, table in enumerate(scores):
        cls = np.where(table.sum(-1)>0, table.argmax(-1), -1)
        new = table.argmax(-1)[np.arange(3)[:, None], np.searchsorted(STARTS, np.maximum(h[..., 1], 0))]
        other = cls[s, np.searchsorted(STARTS, v)]
        picked = ops[j, j*3, ..., 0]
        require((cls[ok] >= 0).all() and (other >= 0).all() and (picked[ok] >= 0).all(),
                'Unobservable control')
        before = cls[s, r]
        measures = {
            'conflict': (cls != new, other != before),
            'new_pickup_conflict': ((cls != new) & (new == 1), (other != before) & (other == 1)),
            'disagree_rule': ((cls != new) & (picked != (new == 1)),
                              (other != before) & (alt[j] != (other == 1))),
            'new_accuracy': (new == truth, other == truth[0, r]),
            'gate_accuracy': (np.where(picked, cls, new) == truth,
                              np.where(alt[j], before, other) == truth[0, r])}
        stats = {}
        for name, (observed, comparison) in measures.items():
            baseline = reduce(comparison)
            stats[name] = {'active': group.estimate(observed, ok), 'alternative': group.estimate(baseline, ok),
                           'difference': group.estimate(observed-baseline, ok)}
        result['r50' if j else 'r18'] = stats
    return result


def summarize(folder):
    report = {'training': training_summary(folder)}
    checks = read(folder/'replay.json')['batch_discrepancies']
    exceptions = {(f"{r['policy']}_{r['test']}", r['gate'], int(r['run'].split('_')[1])-42, r['start']): r
                  for r in checks}
    require(len(exceptions) == len(checks), 'Duplicate numerical discrepancy')
    report['batch_discrepancies'] = checks
    history, scores, controls = reference()
    truth = LABELS[STARTS//605][None, :]
    groups = {name: Sample(scenes) for name, scenes in [('hard', HARD), ('simple', SIMPLE)]}
    with np.load(folder/'actions.npz', allow_pickle=False) as packet:
        ops = packet['ops']
        require(ops.shape == (3, 2, len(NAMES), 3, len(STARTS), 5) and ops.dtype == np.int8,
                'Invalid action layout')
        for policy, h in enumerate(history):
            for j in range(2):
                actual = ops[policy, j, 3*j] if policy == 1 else ops[policy, j, :4]
                require(np.array_equal(actual, controls[policy][j]), 'Reference actions changed')
            systems = [recover(h, table, ops[policy, j], packet, f'{policy}_{j}', 3*j, exceptions)
                       for j, table in enumerate(scores)]
            for name, group in groups.items():
                table = {'paired': paired_conflicts(*systems, group),
                         'intervention': intervention(systems[1], group, truth)}
                for j, z in enumerate(systems):
                    table['r50' if j else 'r18'] = {'events': event_table(z, 3*j, group, truth),
                                                     'behavior': behavior(z, group, 3*j, truth)}
                report.setdefault(name, {})[POLICIES[policy]] = table
        for name, group in groups.items():
            report[name]['movement'] = movement(history[0], scores, ops[0], packet, group, truth)
    require(not exceptions, 'Unmatched numerical discrepancy')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local', action='store_true', help='Recount newly generated records')
    args = parser.parse_args()
    result = summarize(OUT if args.local else PAPER)
    if not args.local:
        require(result == read(PAPER/'results.json'), 'Archived results differ')
    write(OUT/('results.json' if args.local else 'recount.json'), result)
    hard = result['hard']['active18']
    print('Same first time and ordered labels among common conflicts', hard['paired']['same_fraction'])
    print('C intervention on incoming Pickup', hard['intervention']['incoming_pickup']['C_effect'])
