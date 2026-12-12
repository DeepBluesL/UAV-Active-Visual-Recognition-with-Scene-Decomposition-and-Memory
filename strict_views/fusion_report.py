"""Paired endpoint contrasts and first-conflict diagnostics for adaptive fusion."""
import argparse
import gzip
import json
import numpy as np

from .adaptive_fusion import OUT, PAPER
from .conflict_report import Sample
from .fusion_replay import replay
from .protocol import HARD, SIMPLE, LABELS, read, require, write
from .rq4 import LEVELS, STARTS, PAPER as RQ4
from .rq4_report import paired

SETS = {'detail':(0,1,2,3,4),'held_detail':(1,3),'masks':(5,6),
        'mixed':tuple(range(len(LEVELS),len(LEVELS)+5)),
        **{str(size):(i,) for i,size in enumerate(LEVELS)}}
COMPARISONS = {
    'delta':('adaptive',('gate','verifier','unit','condition','fixed','intercept','reliability')),
    'joint_delta':('joint',('gate','verifier','unit','condition','fixed','intercept',
                             'reliability','adaptive','sharpness','sharp_reliability','mean_joint')),
    'sharp_delta':('sharpness',('fixed','unit','condition','mean_sharpness')),
    'nested_delta':('nested_joint',('nested_fixed','unit','joint')),
    'nested_scores_delta':('nested_scores',('nested_fixed',))}


def summarize_subset(last,first,w,supported,old,new,sample,prior):
    y = LABELS[STARTS//605]
    mask = sample.mask
    n = int(mask.sum())
    correct = {k:(v==y).astype(np.int8) for k,v in last.items()}
    acc = {k:100*z[:,:,mask].mean((1,2)) for k,z in correct.items()}
    eligible = supported&((old==y)|(new==y))&mask
    results = dict(starts=n,first_n=int(eligible.sum()),conditions={})
    for tag,index in SETS.items():
        chosen = list(index)
        rates = {k:float(a[chosen].mean()) for k,a in acc.items()
                 if k!='condition' or tag!='mixed'}
        row = dict(accuracy=rates)
        for out,(method,baselines) in COMPARISONS.items():
            row[out] = {}
            for name in baselines:
                if name not in rates:
                    continue
                delta = correct[method][chosen]-correct[name][chosen]
                rec = paired(delta.mean(0),sample,True)
                events = delta[:,:,mask]
                rec.update(rescued=int((events>0).sum()),harmed=int((events<0).sum()))
                row[out][name] = rec
        if len(chosen)==1:
            i = chosen[0]
            expected = prior['levels'][tag]
            for name,pct in [('gate',prior['gate']),('verifier',expected['v']),
                             ('condition',expected['f']),('unit',expected.get('f_fixed_temp',expected['f']))]:
                require(abs(rates[name]-pct)<1.e-8,'RQ4 baseline changed')
            # First supported, informative conflict. The rows that disagree can vary by seed.
            ww = w[0,i][:,eligible]
            disagree = np.isfinite(ww)
            y0 = np.broadcast_to(y,mask.shape)[eligible]
            pred = {k:v[i][:,eligible] for k,v in first.items()}
            vote = pred['verifier']
            row['first'] = dict(
                disagreements=int(disagree.sum()),
                median_weight=float(np.nanmedian(ww)),
                joint_median_weight=float(np.nanmedian(w[1,i][:,eligible])),
                weight_iqr=np.nanquantile(ww,[.25,.75]).tolist(),
                follow_verifier={k:float(100*(z[disagree]==vote[disagree]).mean())
                                 for k,z in pred.items()},
                accuracy_disagree={k:float(100*(z==y0)[disagree].mean()) for k,z in pred.items()},
                accuracy={k:float(100*(z==y0).mean()) for k,z in pred.items()})
        results['conditions'][tag] = row
    return results


def summarize(folder):
    prior = read(RQ4/'results.json')
    samples = {'hard_no_hatch':Sample(HARD[LABELS[HARD-1]!=0]),
               'simple_no_hatch':Sample(SIMPLE[LABELS[SIMPLE-1]!=0]),'hard_all':Sample(HARD)}
    results = {}
    for mode,path,direction,*data in replay(folder):
        case = results.setdefault(mode,{}).setdefault(path,{}).setdefault(direction,{})
        for tag,sample in samples.items():
            if mode=='omit_hatch_train' and tag=='hard_all':
                continue
            case[tag] = summarize_subset(*data,sample,prior[mode][path][direction][tag])
    return results


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local',action='store_true')
    args = parser.parse_args()
    result = summarize(OUT if args.local else PAPER)
    if not args.local:
        with gzip.open(PAPER/'results.json.gz','rt',encoding='utf8') as stream:
            require(result==json.load(stream),'Recount differs from archive')
    write(OUT/('results.json' if args.local else 'recount.json'),result)
    main = result['all_train']['active18']['18to50']['hard_no_hatch']
    for key,item in main['conditions'].items():
        d = item['joint_delta']['fixed']
        print(key,round(item['accuracy']['joint'],4),'vs fixed',round(d['pct'],4),
              np.round(d['ci'],4),'pairs',d['positive_pairs'])
