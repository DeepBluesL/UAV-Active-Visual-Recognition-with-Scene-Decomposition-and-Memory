"""Independent scalar recount of the ResNet18/ResNet50 gate transfer packet."""
import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / 'docs/strict_views'
CLASSES = (0, 1, 3, 2, 4)


def decisions(path, labels, actions):
    """Replay one trajectory without using a vectorized selector or true label."""
    gate = rule = -1
    seen, votes = set(), set()
    for step, view in enumerate(path):
        if view == -1:
            if any(v != -1 for v in path[step:]) or any(a != -1 for a in actions[step-1:]):
                raise ValueError('Inconsistent padding')
            break
        c = int(labels[view])
        action = int(actions[step-1]) if step else 0
        if action not in (0, 1):
            raise ValueError('Illegal gate action')
        if view in seen or c < 0:
            if step and action != 1:
                raise ValueError('Repeated or missing evidence replaced memory')
            continue
        if gate < 0 and action != 0:
            raise ValueError('Did not accept first visible frame')
        if action == 0:
            gate = c
        if c != 1 or rule < 0:
            rule = c
        votes.add(c)
        seen.add(view)
    return len(votes) >= 2, gate == rule, gate


def classes(scores):
    return np.where(scores.sum(axis=-1) > 0, scores.argmax(axis=-1), -1)


def recount(folder):
    with np.load(DOC/'walks.npz', allow_pickle=False) as z:
        oldp, history, oldops = z['p'], z['history'], z['choices']
        scenes = [int(v) for v in z['scenes']]
        runnames = [str(v) for v in z['runs']]
    with np.load(folder/'decisions.npz', allow_pickle=False) as z:
        packet = {k: z[k] for k in z.files}
    results = json.loads((folder/'results.json').read_text(encoding='utf-8'))
    totals = {split: {k: 0 for k in ('n','n18','same18','correct18','n50','same50','correct50',
                                      'common','common_same18','common_same50')}
              for split in ('hard','simple')}
    if scenes != [s for s in range(1,151) if (s-1)%30 >= 20]:
        raise ValueError('Historical test scene order changed')
    for seed in (42,43,44):
        r = runnames.index('x_'+str(seed))
        for fold, columns in enumerate((range(4),range(4,8),range(8,11))):
            name = f'x{fold}_{seed}'
            # X changes every 11 Y positions x 5 heights.
            held = [i for i in range(605) if i//55 in columns]
            rows = [605*i+v for i in range(len(scenes)) for v in held]
            expected = [605*(s-1)+v for s in scenes for v in held]
            if not np.array_equal(packet[name+'_ids'],expected):
                raise ValueError(f'{name}: IDs or held-band coverage differ')
            ops = packet[name+'_ops'][0]
            if not np.array_equal(ops[0,0],oldops[r,rows]):
                raise ValueError(f'{name}: control decisions differ')
            a = classes(oldp[r,rows])
            b = classes(packet[name+'_p50'])
            if not np.array_equal(a<0,b<0):
                raise ValueError(f'{name}: visibility differs')
            old, new = dict(zip(expected,a)), dict(zip(expected,b))
            for j, idx in enumerate(expected):
                path = history[r,rows[j]].tolist()
                if path[0]!=idx or any(q!=-1 and (q//605!=idx//605 or q not in old) for q in path):
                    raise ValueError(f'{name}: start, scene or band mismatch')
                scene = idx//605
                out = totals['hard' if scene%30 >= 25 else 'simple']
                out['n'] += 1
                results18 = decisions(path,old,ops[0,0,j])
                results50 = decisions(path,new,ops[1,3,j])
                both = results18[0] and results50[0]
                out['common'] += int(both)
                for key,(conflict,match,gate) in [('18',results18),('50',results50)]:
                    out['correct'+key] += int(gate==CLASSES[scene//30])
                    out['n'+key] += int(conflict)
                    out['same'+key] += int(conflict and match)
                    out['common_same'+key] += int(both and match)
    for split, counts in totals.items():
        expected = results['active'][split]['check']
        if counts != expected:
            raise ValueError(f'{split}: independent counts differ: {counts} != {expected}')
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=ROOT/'docs/gate_transfer')
    args = parser.parse_args()
    print(json.dumps(recount(args.folder), indent=2))


if __name__ == '__main__':
    main()
