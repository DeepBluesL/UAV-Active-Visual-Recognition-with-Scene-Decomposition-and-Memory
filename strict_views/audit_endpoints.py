"""Independent NumPy recount of first conflicts and terminal predictions from both archives."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_bytes())


def check(path,sha):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
        raise ValueError(f'Changed archive {path}')


def count(h,p,actions,y,endpoint):
    q = p[np.maximum(h,0)]
    labels = np.where((h>=0)&(q.sum(-1)>0),q.argmax(-1),-1)
    held = labels[:,0].copy()
    rule = held.copy()
    conflict = np.zeros(len(h),bool)
    first_ok = np.zeros_like(conflict)
    for t in range(1,h.shape[1]):
        new = labels[:,t]
        valid = (new>=0)&~(h[:,:t]==h[:,t,None]).any(1)
        disagree = valid & (held>=0) & (new!=held)
        first_ok |= ~conflict & disagree & ((actions[:,t-1]==1)==(new==1))
        conflict |= disagree
        rule = np.where(valid & ((rule<0)|(new!=1)|(rule==1)),new,rule)
        held = np.where(valid & (actions[:,t-1]==0),new,held)
    if not np.array_equal(held,endpoint):
        raise ValueError('Reconstructed gate and archived endpoint disagree')
    same = rule==held
    return dict(n=len(h),conflicts=int(conflict.sum()),first_match=int(first_ok.sum()),
                same_on_conflicts=int((same&conflict).sum()),same=int(same.sum()),
                gate_correct=int((held==y).sum()),pickup_correct=int((rule==y).sum()))


def collect():
    base = ROOT/'output/active_evidence_ablations'
    check(base/'results.json',read(base/'verification.json')['results_sha256'])
    meta = read(base/'results.json')
    p = np.zeros((150*605,5),np.float32)
    split = np.arange(150)%30
    for s in np.flatnonzero(split>=20):
        file = ROOT/f'output/map/cache/scenes/{s+1:03d}.npz'
        check(file,read(file.with_suffix('.json'))['npz_sha256'])
        with np.load(file) as z:
            p[605*s:605*(s+1)] = z['probs']
    rows = {}
    for group in ('hard','simple'):
        rows[group] = {}
        for seed in range(42,47):
            entry, = [r for r in meta['artifacts'] if (r['budget_m'],r['seed'],r['split'],r['controller'])
                      ==(40,seed,group,'gain_full')]
            file = base/entry['path']
            check(file,entry['sha256'])
            with np.load(file) as z:
                rows[group][f'old_{seed}'] = count(z['history'],p,
                    z['gate_choices'][:,meta['gate_names'].index('gate2_full')],z['labels'],
                    z['predictions'][:,meta['readouts'].index('gate2_full')])
    path = ROOT/'docs/strict_views/walks.npz'
    check(path,read(path.with_name('active_fits.json'))['packet_sha256'])
    with np.load(path) as z:
        ids = ((z['scenes'][:,None]-1)*605+np.arange(605)).ravel()
        truth = np.array([0,1,3,2,4])[ids//(30*605)]
        for i,name in enumerate(z['runs']):
            p.fill(np.nan)
            p[ids] = z['p'][i]
            for group,selected in [('hard',split[ids//605]>=25),('simple',split[ids//605]<25)]:
                h = z['history'][i,selected]
                if not np.isfinite(p[h[h>=0]]).all():
                    raise ValueError('Invalid test view')
                rows[group][str(name)] = count(h,p,z['choices'][i,selected],truth[selected],
                                                z['direct'][i,selected,3])
    for group,items in rows.items():
        for prefix, seeds in [('old',5),('old',3),('x',3)]:
            subset = [items[f'{prefix}_{s}'] for s in range(42,42+seeds)]
            total = {k:sum(r[k] for r in subset) for k in subset[0]}
            items[f'{prefix}_{seeds}_seeds'] = total
            print(group,prefix,seeds,total['same_on_conflicts'],total['conflicts'],
                  round(100*total['same_on_conflicts']/total['conflicts'],4))
    return rows


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'output/gate_shift/endpoint_audit.json')
    args = parser.parse_args()
    result = collect()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_bytes((json.dumps(result,indent=2)+'\n').encode())
