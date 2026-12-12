"""Archive all active paths, validate them and independently recount the readouts."""
import argparse
from pathlib import Path

import numpy as np

from .protocol import (DOCS, ROOT, OUT, TEST, HARD, SIMPLE, LABELS, SEEDS, bands, components,
                       digest, partition, read, write, require)
from .summarize import paired
from .verify_walk import verify

NAMES = ('start','final','latest','pickup','max_confidence','mean','gate')
RUNS = tuple(f'{k}_{s}' for k in ('x','y') for s in SEEDS[k])
ACTIVE = OUT/'active'


def pack(out):
    record = read(ACTIVE/'runs.json')
    spec = record['identity']
    fits = read(OUT/'checked/fits.json')
    train, _, _ = partition(read(DOCS/'context_edges.json'))
    require(spec['training']==train.tolist() and spec['split']==digest(OUT/'split.json')
            and spec['budget']==40 and spec['cost']==.001, 'Unexpected active protocol')
    for path, expected in spec['code'].items():
        require(digest(ROOT/path)==expected, f'Active code changed: {path}')
    for key in ('train','test'):
        file = ACTIVE/(key+'_features.json')
        require(digest(file)==record['features'][key], 'Feature manifest changed')
        scenes = train if key=='train' else TEST
        require(set(read(file))=={f'{m}/{s}' for s in scenes for m in ('map','ibe_map')},
                'Wrong feature partition')
    require(len(record['runs'])==12, 'Incomplete active experiment')
    out.mkdir(parents=True,exist_ok=True)
    arrays = {k:[] for k in ('history','choices','distance','p','direct')}
    for name in RUNS:
        axis, seed = name.split('_')
        parts = {k:[] for k in arrays}
        for f in range(3):
            key = f'{axis}{f}_{seed}'
            folder = ACTIVE/key
            entry = record['runs'][key]
            require(entry['label_replay'] and entry['weights']==digest(folder/'models.pt') and
                    entry['training']==digest(folder/'training.json') and
                    entry['walk']==digest(folder/'walk.npz') and
                    spec['upstream'][key]==fits['fits'][key]['sha256']['upstream.pt'],
                    'Bad fold provenance')
            fit = read(folder/'training.json')
            require(fit['identity']=={'name':key,'inputs':spec,
                    'training_features':read(ACTIVE/'train_features.json')}
                    and fit['weights']==entry['weights'],'Fit trained on another partition')
            expected = (605*(TEST[:,None]-1)+np.flatnonzero(bands(axis,f)[1])).ravel()
            with np.load(folder/'walk.npz',allow_pickle=False) as z:
                require(np.array_equal(z['history'][:,0],expected),'Unexpected starts')
                for k in parts:
                    require(len(z[k])==len(expected),'Row mismatch')
                    parts[k].append(z[k])
        order = np.concatenate(parts['history'])[:,0].argsort()
        for k in parts:
            arrays[k].append(np.concatenate(parts[k])[order])
    file = out/'walks.npz'
    np.savez_compressed(file,runs=RUNS,scenes=TEST,**{k:np.stack(v) for k,v in arrays.items()})
    record['packet_sha256'] = digest(file)
    record['verifier'] = {f:digest(ROOT/'strict_views'/f) for f in ('verify_walk.py','walk_packet.py')}
    write(out/'active_fits.json',record)
    return file


def summarize_walks(path):
    with np.load(path,allow_pickle=False) as z:
        require(z['runs'].tolist()==list(RUNS) and np.array_equal(z['scenes'],TEST),
                'Walk repeat or scene order changed')
        h, choices, dist, p, direct = (z[k] for k in ('history','choices','distance','p','direct'))
    require(all(len(x)==len(RUNS) for x in (h,choices,dist,p,direct)), 'Missing repeat')
    require(np.all((p.sum(2)>0)==(p[0].sum(1)>0)), 'Visibility changed across repeats')
    with np.load(path.with_name('predictions.npz'),allow_pickle=False) as single:
        require(np.array_equal(single['visible'].ravel(),p[0].sum(1)>0),
                'Single-frame and active rows have different visibility')
    predictions, conflicts = [], []
    for i, name in enumerate(RUNS):
        pred, conflict = verify(h[i],choices[i],dist[i],p[i],name[0],TEST)
        require(np.array_equal(pred[:,[1,4,5,6]],direct[i]),
                f'Direct readouts disagree with independent replay in {name}')
        predictions.append(pred)
        conflicts.append(conflict)
    result = {'scope':'same_asset_exploratory','packet_sha256':digest(path),
              'methods':NAMES,'runs':RUNS,'verified_records':int(dist.size)}
    predictions = np.stack(predictions).reshape(4,50,605,len(NAMES))
    targets = LABELS[TEST-1][None,:,None,None]
    for split, scenes in [('hard',HARD),('simple',SIMPLE)]:
        keep = np.isin(TEST,scenes)
        groups = components(read(DOCS/'context_edges.json'))[scenes-1]
        q = predictions[:,keep]
        correct = q==targets[:,keep]
        pairs = np.stack(conflicts).reshape(4,50,605)[:,keep]
        metres = dist.reshape(4,50,605)[:,keep]
        totals = {}
        for group, sel in [('x_three_seeds',slice(3)), *[(r,slice(i,i+1)) for i,r in enumerate(RUNS)]]:
            rows = correct[sel]
            conflict = pairs[sel]
            same = q[sel,:,:,3]==q[sel,:,:,6]
            n = rows[...,0].size
            scores = {k:int(rows[...,j].sum()) for j,k in enumerate(NAMES)}
            totals[group] = {'n':n,'correct':scores,'all_pct':{k:100*v/n for k,v in scores.items()},
                             'unknown_gate':int((q[sel,:,:,6]<0).sum()),
                             'mean_metres':float(metres[sel].mean()),
                             'conflicts':int(conflict.sum()),
                             'gate_pickup_same_on_conflicts':int((same&conflict).sum()),
                             'per_scene_correct':{k:rows[...,j].sum((0,2)).tolist()
                                                  for j,k in enumerate(NAMES)}}
        result[split] = {'scenes':scenes.tolist(),'totals':totals,'x_differences':{
            'gate_minus_'+m:paired(correct[:3,...,6],correct[:3,...,j],groups)
            for j,m in enumerate(NAMES[:-1])}}
    result['primary_active'] = result['hard']['x_differences']['gate_minus_latest']
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pack',action='store_true',help='Build the archive from local training products')
    parser.add_argument('--out',type=Path)
    args = parser.parse_args()
    path = pack(OUT/'checked') if args.pack else DOCS/'walks.npz'
    target = args.out or (OUT/'checked/active_results.json' if args.pack else OUT/'walk_recount.json')
    result = summarize_walks(path)
    write(target,result)
    print(result['primary_active'])
