"""Post hoc paired decomposition of training changes and first conflicts."""
import argparse
import json
from zipfile import ZipFile

import numpy as np

from .analyze_shift import BASE, DOC, REPEATS, pieces, replay, stats, attribution
from .protocol import (DOCS, LABELS, TEST, HARD, SIMPLE, components, read, write, require, digest)


def decompose_first(old,new,truth):
    output = {}
    for key,data in [('old',old),('strict',new)]:
        ok = data['conflict']
        left,right = data['previous'][ok],data['first'][ok]
        y = np.broadcast_to(truth,ok.shape)[ok]
        retain = data['keep'][ok]
        fields = {'n':np.ones_like(retain),'match':retain==(right==1),'keep':retain,
                  'old_correct':left==y,'new_correct':right==y,
                  'gate_correct':np.where(retain,left,right)==y,
                  'rule_correct':np.where(right==1,left,right)==y}
        output[key] = {name:np.bincount((5*left+right)[mask],minlength=25).reshape(5,5).tolist()
                       for name,mask in fields.items()}
    support = (np.array(output['old']['n'])>0)&(np.array(output['strict']['n'])>0)
    w,r = [],[]
    for key in ['old','strict']:
        n = np.array(output[key]['n'])[support]
        w.append(n/n.sum())
        r.append(np.array(output[key]['match'])[support]/n)
        output[key]['overlap_count'] = int(n.sum())
    output['common_ordered_pairs'] = int(support.sum())
    output['frequency_pp'] = float(50*((w[1]-w[0])@(r[1]+r[0])))
    output['within_pair_pp'] = float(50*((w[1]+w[0])@(r[1]-r[0])))
    output['total_on_support_pp'] = float(100*(w[1]@r[1]-w[0]@r[0]))
    require(abs(output['frequency_pp']+output['within_pair_pp']-output['total_on_support_pp'])<1e-7,
            'First conflict decomposition failed')
    return output


def target_effects(rows,groups):
    indicators = [rows[k]['equal']&rows[k]['conflict'] for k in ['00','01','10','11']]
    g = np.stack([groups==k for k in np.unique(groups)]).astype(int)
    hits = np.stack([g@a.sum((0,2)) for a in indicators],axis=1)
    n = g@rows['00']['conflict'].sum((0,2))
    contrasts = {'score_slots':[-.5,-.5,.5,.5], 'correctness_targets':[-.5,.5,-.5,.5],
                 'joint':[-1,0,0,1],'interaction':[1,-1,-1,1]}
    count = np.random.default_rng(20261210).multinomial(len(g),np.full(len(g),1/len(g)),10000)
    draws = count@hits/(count@n)[:,None]*100
    result = {}
    for name,weights in contrasts.items():
        estimates = draws@weights
        result[name] = {'pp':float(hits.sum(0)@weights/n.sum()*100),
                        'interval':np.quantile(estimates,[.025,.975]).tolist()}
    return result


def analyze(folder):
    manifest = read(folder/'targets.json')
    require(manifest['sha256']==digest(folder/'targets.npz') and
            manifest['plan']==digest(DOC/'FOLLOWUP.md'),'Stale target intervention')
    result = {}
    graph = components(read(DOCS/'context_edges.json'))
    with ZipFile(folder/'cases.zip') as archive, np.load(folder/'targets.npz',allow_pickle=False) as changes:
        meta = json.loads(archive.read('manifest.json'))
        for split, scenes in [('hard',HARD),('simple',SIMPLE)]:
            truth = LABELS[scenes-1][None,:,None]
            groups = graph[scenes-1]
            runs = []
            for repeat in REPEATS:
                components_by_name,starts = {},[]
                for key,z in pieces(archive,meta,repeat):
                    h = z['h'][1]
                    mask = np.isin(h[:,0]//605+1,scenes)
                    starts.append(h[mask,0])
                    targets = changes[key]
                    require(np.array_equal(targets[0],z['alt'][3]) and
                            np.array_equal(targets[3],z['ops'][7]),'Target endpoints changed')
                    mapping = dict(zip(manifest['folds'][key]['keys'],targets))
                    for name in ['old',*mapping]:
                        j = 0 if name=='old' else 1
                        decisions = z['ops'][0] if not j else mapping[name]
                        r,_ = replay(z['top1'][j,j,mask],decisions[mask],z['h'][j,mask],
                                     LABELS[h[mask,0]//605])
                        components_by_name.setdefault(name,[]).append(r)
                order = np.concatenate(starts).argsort()
                runs.append({key:{k:np.concatenate([p[k] for p in v])[order].reshape(1,len(scenes),605)
                             for k in v[0]} for key,v in components_by_name.items()})
            summary = {}
            for group,idx in [('x_pooled',[0,1,2]),*[(k,[i]) for i,k in enumerate(REPEATS)]]:
                rows = {k:{a:np.concatenate([runs[i][k][a] for i in idx]) for a in runs[idx[0]][k]}
                        for k in runs[idx[0]] if all(k in runs[i] for i in idx)}
                old,new = rows['old'],rows['11']
                common = old['conflict']&new['conflict']
                strata = {}
                for key,r,mask in [('common_old',old,common),('common_strict',new,common),
                                   ('lost_old',old,old['conflict']&~common),
                                   ('gained_strict',new,new['conflict']&~common)]:
                    strata[key] = {'n':int(mask.sum()),'matched':int(r['equal'][mask].sum()),
                                   'agreement_pct':100*float(r['equal'][mask].mean())}
                summary[group] = {'effects':target_effects(rows,groups),
                                  'metrics':{k:stats(v,truth) for k,v in rows.items()},
                                  'first_pair_decomposition':decompose_first(old,new,truth),
                                  'conflict_cohorts':strata}
            result[split] = summary
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local',action='store_true')
    args = parser.parse_args()
    report = analyze(BASE if args.local else DOC)
    if not args.local:
        require(report==read(DOC/'target_results.json'),'Target recount mismatch')
    write(BASE/('target_results.json' if args.local else 'target_recount.json'),report)
    print(report['hard']['x_pooled']['effects'])
