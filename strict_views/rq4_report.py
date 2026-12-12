"""Paired start-level and fixed first-conflict estimates for RQ4."""
import argparse
import numpy as np

from .conflict_report import Sample
from .rq4 import OUT, PAPER, POLICIES, STARTS, LEVELS
from .rq4_replay import replay, SCALES
from .protocol import LABELS, HARD, SIMPLE, read, write, require


def paired(delta,sample,mask):
    # Never bootstrap the nine model pairs as if they were nine independent scenes.
    valid = sample.mask & mask
    z = np.where(valid,delta,0)
    est = sample.estimate(z.mean(0),valid)
    n = valid.sum(1)
    require(np.all(n>0),'Empty seed subset')
    grid = 100*z.sum(2)/n
    est.update(grid=grid.tolist(),positive_pairs=int((grid>0).sum()),
               stable=bool(min(est['by_seed'])>0 and est['ci'][0]>0))
    return est


def subset(pred,sample,truth,mask,first=False):
    valid = sample.mask & mask
    hit = {k:(v==truth).astype(np.int8) for k,v in pred.items()}
    g = hit['gate']
    def compare(d):
        return paired(d,sample,mask)
    def count(x):
        return int(x[:,valid].sum())
    def accuracy(x):
        return 100*count(x)/(g.shape[0]*int(valid.sum()))
    def diff(a,b):
        d = a-b
        return dict(compare(d),rescued=count(d>0),harmed=count(d<0))
    result = dict(n=int(valid.sum()),gate=accuracy(g),levels={},scale={})
    result['groups'] = int(len(np.unique(sample.group[sample.by_seed(valid).sum(0)>0])))
    clean = hit['f128']-hit['v128']
    for side in (*LEVELS,'Cached'):
        key = str(side)
        v,f = hit['v'+key],hit['f'+key]
        row = dict(v=accuracy(v),f=accuracy(f),vs_v=diff(f,v),vs_g=diff(f,g),
                   vs_clean_gain=compare(f-v-clean),v_change=compare(v-hit['v128']),
                   f_change=compare(f-hit['f128']))
        if first:
            require(((f==g)|(f==v))[:,valid].all(),'Decision not on the shared first pair')
            row.update(g_only=count(g>v),v_only=count(v>g))
        if key in ('128','Cached'):
            legacy = hit['latest'+key]
            row.update(legacy_v=accuracy(legacy),memory_effect=diff(v,legacy))
        else:
            raw = hit['raw'+key]
            row.update(f_fixed_temp=accuracy(raw),fixed_vs_v=compare(raw-v),
                       calibration_effect=compare(f-raw))
        result['levels'][key] = row
    for scale in SCALES:
        f = hit['f128' if scale==1 else 'scale'+str(scale)]
        result['scale'][str(scale)] = dict(f=accuracy(f),vs_v=compare(f-hit['v128']))
    result['primary'] = result['levels']['16']['vs_clean_gain']
    result['center_vs_corners'] = compare(hit['fcenter']-hit['vcenter']
                                          -hit['fcorners']+hit['vcorners'])
    # Post hoc two-factor breakdown. Average both orders on each paired start.
    weak = hit['f16']-hit['v16']
    sign = hit['weak_sign']-hit['v16']
    size = hit['weak_size']-hit['v128']
    sign_delta = (sign-clean+weak-size)*.5
    size_delta = (size-clean+weak-sign)*.5
    require(np.array_equal(sign_delta+size_delta,weak-clean),'Inconsistent decomposition')
    result['crossed'] = dict(change_sign_first=compare(sign),change_size_first=compare(size),
                             sign_term=compare(sign_delta),size_term=compare(size_delta))
    return result


def summarize(folder):
    result = {}
    truth = LABELS[STARTS//605]
    samples = {'hard_no_hatch': Sample(HARD[LABELS[HARD-1]!=0]),
               'simple_no_hatch': Sample(SIMPLE[LABELS[SIMPLE-1]!=0]),
               'hard_all': Sample(HARD)}
    for mode,k,direction,last,initial,q,supported,old,new in replay(folder):
        condition = result.setdefault(mode,{}).setdefault(POLICIES[k],{}).setdefault(direction,{})
        eligible = supported & ((old==truth)|(new==truth))
        oracle = (q==truth[None,:,None]).any(-1)
        for key,sample in samples.items():
            if mode=='omit_hatch_train' and key=='hard_all':
                continue
            full = subset(last,sample,truth,True)
            full['ceiling'] = float(100*oracle[sample.mask].mean())
            full['first'] = subset(initial,sample,truth,eligible,True)
            condition[key] = full
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local',action='store_true')
    args = parser.parse_args()
    result = summarize(OUT if args.local else PAPER)
    if not args.local:
        require(result==read(PAPER/'results.json'),'Archived estimates differ')
    write(OUT/('results.json' if args.local else 'recount.json'),result)
    main = result['all_train']['active18']['18to50']['hard_no_hatch']
    print('16 vs 128, change in F minus V (pp)',main['primary'])
    for size,item in main['levels'].items():
        print(size,'V, F, F-V, F-G',*[round(x,4) for x in
              (item['v'],item['f'],item['vs_v']['pct'],item['vs_g']['pct'])])
