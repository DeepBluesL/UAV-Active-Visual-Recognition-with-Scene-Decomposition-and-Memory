"""Retrospective agreement ceilings for finite families of class-only explanations."""
import argparse
import json
from zipfile import ZipFile

import numpy as np

from .analyze_shift import BASE, DOC, pieces, replay, REPEATS
from .protocol import TEST, HARD, SIMPLE, LABELS, require, read, write


def rules(q,h):
    # Columns enumerate every binary partition of the five class labels.
    block = ((np.arange(32)[None,:] >> np.arange(5)[:,None]) & 1).astype(bool)
    held = np.repeat(q[:,0,None],32,axis=1)
    col = np.arange(32)
    for t in range(1,6):
        valid = (q[:,t]>=0)&~(h[:,:t]==h[:,t,None]).any(1)
        prefer_old = (held>=0)&~block[held,col]&block[q[:,t]]
        held = np.where(valid[:,None]&~prefer_old,q[:,t,None],held)
    return held


def bounds(rows):
    n = int(sum(r[0] for r in rows))
    match = np.stack([r[1] for r in rows])
    single = np.array([1,2,4,8,16])
    result = {'conflicts':n,'pickup_match':int(match[:,2].sum()),'per_fit_matches':match.tolist(),
              'per_fit_n':[int(r[0]) for r in rows]}
    for key,ix in [('one',single),('any',np.arange(32))]:
        m = match[:,ix]
        result[key] = {'global_pct':float(100*m.sum(0).max()/n),
                       'per_fit_pct':float(100*m.max(1).sum()/n),
                       'global_mask':int(ix[m.sum(0).argmax()]),'per_fit_masks':ix[m.argmax(1)].tolist()}
    return result


def analyze(folder):
    result = {}
    with ZipFile(folder/'cases.zip') as archive:
        meta = json.loads(archive.read('manifest.json'))
        for split,scenes in [('hard',HARD),('simple',SIMPLE)]:
            results = {k:[] for k in ('old','strict','y_42')}
            for repeat in REPEATS:
                for _,z in pieces(archive,meta,repeat):
                    keep = np.isin(z['h'][0,:,0]//605+1,scenes)
                    for i in ([0,1] if repeat[0]=='x' else [1]):
                        path = z['h'][i,keep]
                        q = z['top1'][i,i,keep]
                        row,_ = replay(q,z['ops'][7*i,keep],path,LABELS[path[:,0]//605])
                        pred = rules(q,path)
                        require(np.array_equal(pred[:,2],row['rule']) and
                                np.array_equal(pred[:,0],row['latest']),'Rule mismatch')
                        sel = row['conflict']
                        hits = (pred[sel]==row['gate'][sel,None]).sum(0)
                        key = ('old','strict')[i] if repeat[0]=='x' else 'y_42'
                        results[key].append((sel.sum(),hits))
            result[split] = {k:bounds(v) for k,v in results.items()}
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local',action='store_true')
    args = parser.parse_args()
    result = analyze(BASE if args.local else DOC)
    if not args.local:
        require(result==read(DOC/'rule_bounds.json'),'Rule ceiling mismatch')
    write(BASE/('rule_bounds.json' if args.local else 'rule_recount.json'),result)
    for s,split in result.items():
        for k,r in split.items():
            print(s,k,r['one'],r['any'])
