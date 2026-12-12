"""Recompute decisions and memory by absolute view ID, sharing only the feature extraction."""
import argparse
import gzip
import json
import numpy as np

from .protocol import LABELS, HARD, bands, read, require, digest, ROOT
from .rq4 import STARTS, reference, pairs, REGIMES
from .semantic_evidence import OUT, PAPER, CONDITIONS, signals
from .semantic_replay import inputs
from .verify_fusion import trace

RULES = ('base','SVC','aug_base','aug_SVC','unit')
N = len(STARTS)


def classify(prob,a,b,values,frame,omit,models):
    old,new = (tuple(x[i] for x in frame) for i in (a,b))
    take,stay = values.T
    g = take-stay
    d,_,blocks = signals(g,old,new,prob[a],prob[b],omit)
    full = np.column_stack([blocks[k] for k in ('base','S','V','C')])
    result = []
    for m in models:
        for name in ('base','SVC'):
            fit = m[name]
            x = blocks['base'] if name=='base' else full
            score = np.full(len(g),fit['coef'][0])
            for col,mu,sd,coef in zip(x.T,fit['mu'],fit['sd'],fit['coef'][1:],strict=True):
                score += (col-mu)/sd*coef
            result.append(g+np.exp(np.clip(score,-20,20))*d>=0)
    return np.stack([*result,take+d>=stay])


def verify(folder):
    if folder==OUT:
        report = read(OUT/'results.json')
    else:
        for path,sha in read(PAPER/'replay.json').items():
            require(digest(ROOT/path)==sha,f'Changed replay file {path}')
        with gzip.open(PAPER/'results.json.gz','rt',encoding='utf8') as f:
            report = json.load(f)
    scores,q,code,scale,gates,_,models,_,_,aug = inputs(folder)
    histories,probs,_ = reference()
    y = LABELS[STARTS//605]
    hard = np.isin(STARTS//605+1,HARD)&(y!=0)
    for omit,mode in enumerate(REGIMES):
        counts = np.zeros((len(CONDITIONS),len(RULES),3,3),int)
        for t in range(3):
            prob = probs[1][t]
            labels = np.where(prob.sum(1)>0,prob.argmax(1),-1)
            h = histories[0][t,hard]
            path = np.where(h<0,-1,np.searchsorted(STARTS,h))
            a,b = pairs(histories,t)
            mask = hard[a]&(labels[a]>=0)&(labels[b]>=0)
            a,b = a[mask],b[mask]
            keys = a*N+b
            use = (labels[a]!=labels[b])&(labels[a]>=omit)&(labels[b]>=omit)
            folds = [np.flatnonzero(use&bands('x',f)[1][STARTS[a]%605]) for f in range(3)]
            require(sum(map(len,folds))==use.sum(),'Fold coverage')
            for s in range(3):
                gate = gates[t][omit,1,s,mask]
                for i in range(len(CONDITIONS)):
                    frame = scores[omit,i],q[i],code[omit,i],scale[omit,i]
                    pick = np.tile(gate[:,0]>=gate[:,1],(len(RULES),1))
                    for f,ix in enumerate(folds):
                        key = f'{mode}_18_x{f}_{42+s}'
                        pick[:,ix] = classify(prob,a[ix],b[ix],gate[ix],frame,omit,
                                              (models[key],aug[key]))
                    counts[i,:,s,t] = (trace(path,labels,keys,pick)==y[hard]).sum(1)
        ref = report[mode]['active18']['18to50']['hard_no_hatch']['results']
        groups = {str(k):[i] for i,k in enumerate(CONDITIONS)}
        groups.update(masks=[5,6],strips=[7,8,9,10],detail=list(range(5)))
        for name,ids in groups.items():
            totals = counts[ids].sum(0)
            n = len(ids)*hard.sum()
            for rule,c in zip(RULES,totals):
                require(c.sum()==round(n*9*ref[name]['accuracy'][rule]/100),f'{name} {rule} totals')
            b,e,ab,ae,unit = totals
            for label,diff in [('SVC_vs_base',e-b),('aug_SVC_vs_aug_base',ae-ab),
                               ('aug_SVC_vs_unit',ae-unit),('interaction',ae-ab-e+b)]:
                require(np.allclose(100*diff/n,ref[name]['delta'][label]['grid'],rtol=0,atol=1e-10),
                        f'{name} {label} grid mismatch')
        print(mode,'center + corners totals',dict(zip(RULES,counts[5:7].sum((0,2,3)).tolist())))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local',action='store_true')
    verify(OUT if parser.parse_args().local else PAPER)
