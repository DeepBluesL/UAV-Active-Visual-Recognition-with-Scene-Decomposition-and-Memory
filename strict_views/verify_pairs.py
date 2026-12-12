"""Scalar recount from raw NPZ arrays, independent of vectorized cohort code."""
import argparse
from pathlib import Path
import json

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT/'docs'
TARGETS = ('base', 'all', 'C_only', 'R_only', 'transition_matched', 'count_matched')


def check(folder):
    book = json.loads((folder/'results.json').read_bytes())
    transfer = json.loads((folder/'cross_results.json').read_bytes())
    totals = {name: np.zeros(11, int) for name in ('hard', 'simple')}
    retained = {name: np.zeros(6, int) for name in totals}
    correct = {name: np.zeros((3, 3, 3, 5), int) for name in totals}
    with np.load(folder/'cross.npz') as cross:
        swapped = cross['ops'][0, 1, 0]
    with np.load(DOC/'strict_views/walks.npz') as base, np.load(folder/'actions.npz') as new:
        scenes = base['scenes'].tolist()
        histories, scores, decisions = base['history'][:3], base['p'][:3], new['ops'][0]
        if not np.array_equal(decisions[0, 0], base['choices'][:3]):
            raise ValueError('R18 control changed')
    with np.load(DOC/'gate_transfer/decisions.npz') as data:
        for i, seed in enumerate((42,43,44)):
            for fold in range(3):
                key = f'x{fold}_{seed}'
                ids = data[key+'_ids'].tolist()
                p50 = data[key+'_p50']
                actions = data[key+'_ops'][0,1,3]
                label50 = {v: int(p.argmax()) if p.sum() else -1 for v,p in zip(ids,p50)}
                for local, first in enumerate(ids):
                    scene = first//605+1
                    split = 'hard' if (scene-1)%30 >= 25 else 'simple'
                    offset = scenes.index(scene)*605
                    row = offset+first%605
                    history = histories[i,row]
                    if first != history[0] or not np.array_equal(actions[local],decisions[1,3,i,row]):
                        raise ValueError('Unpaired path or S50 control')
                    old = [-1,-1]
                    event = [None,None]
                    seen = set()
                    for t,v in enumerate(history.tolist()):
                        if v < 0:
                            break
                        if v in seen:
                            continue
                        seen.add(v)
                        p = scores[i,offset+v%605]
                        labels = (int(p.argmax()) if p.sum() else -1, label50[v])
                        for j,c in enumerate(labels):
                            if c < 0 or event[j] is not None:
                                continue
                            if old[j] == -1:
                                old[j] = c
                            elif c != old[j]:
                                event[j] = (t,old[j],c)
                    count = totals[split]
                    count[0] += 1
                    a,b = event
                    if a and b:
                        count[1] += 1
                        count[2] += int(a==b)
                        if a==b:
                            count[3] += int(decisions[0,0,i,row,a[0]-1] != decisions[1,3,i,row,b[0]-1])
                    for j,entry in enumerate(event):
                        if entry:
                            count[4+3*j] += 1
                            if entry[2] == 1:
                                count[5+3*j] += 1
                                count[6+3*j] += decisions[j,3*j,i,row,entry[0]-1]
                                if j:
                                    retained[split] += decisions[1,2:8,i,row,entry[0]-1]
                    count[10] += int(bool(a and b and a[0] != b[0]))
                    # Last accepted frame reproduces each terminal class, including an empty start.
                    true_class = (0, 1, 3, 2, 4)[(scene-1)//30]
                    accepted = np.where(swapped[:, :, i, row] == 0, np.arange(1,6), 0).max(-1)
                    category = np.array([label50[v] for v in history.tolist() if v >= 0])
                    correct[split][:,:,i,true_class] += category[accepted] == true_class
    for split, v in totals.items():
        row = book[split]['active18']
        both = row['paired']
        stable = both['same_step_pair']
        ref = [45375, both['both']['n'], stable['n'],
               round(stable['decision_change']['pct']*stable['n']/100)]
        for tag in ('r18','r50'):
            z = row[tag]['events']
            ref.extend([z['all']['n'],z['new_pickup']['n'],z['new_pickup']['keep']])
        ref.append(both['different_step']['n'])
        if v.tolist() != ref:
            raise ValueError(f'{split} counts disagree: {v} vs {ref}')
        trial = row['intervention']['incoming_pickup']
        expected = [round(trial[k]['pct']*trial[k]['n']/100) for k in TARGETS]
        if retained[split].tolist() != expected:
            raise ValueError('Supervision contrasts disagree')
        transfer_row = transfer[split]['active18']['r50']
        grid = np.array(transfer_row['accuracy_grid'])[0]
        if not np.array_equal(np.rint(grid*15125/100), correct[split].sum(-1)):
            raise ValueError('Transfer counts disagree')
        gain = (correct[split][2] - correct[split][0]).sum((0,1))
        for i, label in enumerate(('Hatchback','Pickup','Sedan','Sportscar','SUV')):
            if round(transfer_row['by_asset'][label]['pct']*(9*3025)/100) != gain[i]:
                raise ValueError('Class gain mismatch')
        print(split, 'starts, common, exact, gate changes:', v[:4].tolist(),
              'R50 retention counts:', expected, 'net gains:', gain.tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local', action='store_true')
    check((ROOT/'output' if parser.parse_args().local else DOC)/'conflict_pairs')
