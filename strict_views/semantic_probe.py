"""Privileged first-event diagnostic only. Never imported by the learned rules."""
import argparse
import gzip
import json
import numpy as np

from .protocol import LABELS, HARD, TEST, read, write, require
from .rq4 import STARTS, POLICIES, REGIMES, pairs, reference, PAPER as RQ4
from .rq4_replay import load, N
from .semantic_evidence import PAPER, OUT
from .semantic_report import comparison, CENTRE
from .rq4_report import paired
from .conflicts import first_labels, memory_at
from .transfer_report import path_scores
from .conflict_report import Sample

CASES = {'clean':(0,0),'center':(CENTRE,CENTRE),'corners':(6,6),
         'old_masked':(CENTRE,0),'new_masked':(0,CENTRE)}


def first_event(h,prob,keys,scores,gates,ops,sample,omit,reference_rows):
    _,labels,_,conflict = path_scores(h,prob)
    _,step,u,v = first_labels(h,labels)
    y = LABELS[STARTS//605]
    eligible = sample.mask&conflict&(u>=omit)&(v>=omit)
    mask = eligible&((u==y)|(v==y))
    memory = np.stack([memory_at(h,actions,step) for actions in ops])
    hits = {k:np.zeros((len(CASES),3,3,N),bool)
            for k in ('gate','verifier','unit','old','new','gate_old','gate_new')}
    for t in range(3):
        r = np.flatnonzero(eligible[t])
        a,b = u[t,r],v[t,r]
        curr = np.searchsorted(STARTS,h[t,r,step[t,r]])
        for s in range(3):
            prior = np.searchsorted(STARTS,memory[s,t,r])
            require(np.array_equal(prob[t,prior].argmax(1),a)
                    and np.array_equal(prob[t,curr].argmax(1),b),'Wrong memory proposals')
            key = prior*N+curr
            ix = np.searchsorted(keys[t],key)
            require(np.array_equal(keys[t][ix],key),'Unknown first pair')
            take,keep = gates[t][s,ix].T
            for i,(left,right) in enumerate(CASES.values()):
                x,z = scores[left,prior],scores[right,curr]
                avg = (x+z)*.5
                rows = np.arange(len(r))
                old,new,d = (q[rows,b]-q[rows,a] for q in (x,z,avg))
                votes = dict(gate=take>=keep,verifier=d>=0,unit=take+d>=keep,
                             old=old>=0,new=new>=0,gate_old=take+old>=keep,gate_new=take+new>=keep)
                for name,vote in votes.items():
                    hits[name][i,s,t,r] = np.where(vote,b,a)==y[r]
    out = {}
    info = dict(mask=mask,old=u,new=v,step=step,memory=memory,
                current=np.take_along_axis(h,step[...,None],axis=-1)[...,0])
    for name,ref in reference_rows.items():
        if name=='strips':
            continue
        rows = [-2,-1] if name=='one_masked' else [list(CASES).index(name)]
        h = {k:z[rows] for k,z in hits.items()}
        joint = ~h['gate']&~h['verifier']&mask
        potential = joint&(h['old']|h['new'])
        require(joint.sum()==ref['both_wrong'] and mask.sum()==ref['n'],'Joint failures changed')
        for k in ('gate','verifier','unit'):
            require(abs(100*h[k][:,:,mask].mean()-ref['accuracy'][k])<1e-9,'First accuracy changed')
        row = dict(both_wrong=int(joint.sum()),one_view_correct=int(potential.sum()))
        if 'masked' in name:
            for prefix,target in [('', 'verifier'),('gate_','unit')]:
                clean = np.stack([hits[prefix+('new' if list(CASES)[i]=='old_masked' else 'old')][i]
                                  for i in rows])
                row[prefix+'clean'] = dict(accuracy=100*clean[:,:,mask].mean(),
                    against=target,delta=comparison(clean,h[target],sample,mask))
            if name=='one_masked':
                require(abs(row['clean']['accuracy']-ref['clean_vote'])<1e-9,'Unmasked vote changed')
                diff = (h['old']!=h['new'])&mask
                require(diff.sum()==ref['views_differ']['n'],'Frame disagreement changed')
                row['correct_on_disagreement'] = int(h['verifier'][diff].sum())
                for prefix,target in [('', 'verifier'),('gate_','unit')]:
                    old_effect = h[prefix+'new'][0].astype(np.int8)-h[target][0]
                    new_effect = h[prefix+'old'][1].astype(np.int8)-h[target][1]
                    row[prefix+'old_minus_new_effect'] = paired(old_effect-new_effect,sample,mask)
                    info[target] = old_effect-new_effect
        out[name] = row
    return out,info


def match(left,right,sample):
    common = left['mask']&right['mask']
    pair = common&(left['old']==right['old'])&(left['new']==right['new'])
    exact = pair&(left['step']==right['step'])&(left['memory']==right['memory']).all(0)
    out = {}
    for label,mask in [('common',common),('pair',pair),('step_memory',exact)]:
        present = mask.reshape(3,len(TEST),605).any((0,2))[sample.select]
        changed = left['current']!=right['current']
        row = dict(n=int(mask.sum()),groups=int(len(np.unique(sample.group[present]))),
                   changed_view=int((mask&changed).sum()),by_seed=mask.sum(1).tolist())
        if mask.any(1).all():
            for name in ('verifier','unit'):
                delta = left[name]-right[name]
                if label=='step_memory':
                    require(not delta[:,mask&~changed].any(),'Identical pairs gave different effects')
                row[name] = dict(active=paired(left[name],sample,mask)['pct'],
                                 vertical=paired(right[name],sample,mask)['pct'],
                                 delta=paired(delta,sample,mask))
        out[label] = row
    return out


def run(folder):
    if folder==OUT:
        report = read(OUT/'results.json')
    else:
        with gzip.open(PAPER/'results.json.gz','rt',encoding='utf8') as f:
            report = json.load(f)
    sample = Sample(HARD[LABELS[HARD-1]!=0])
    histories,probs,_ = reference()
    keys = [a*N+b for a,b in (pairs(histories,t) for t in range(3))]
    scores,_,_,gates,prev,_ = load(RQ4)
    result = {}
    for omit,mode in enumerate(REGIMES):
        for j,direction in enumerate(('50to18','18to50')):
            data = {}
            for k,path in enumerate(POLICIES):
                rows = report[mode][path][direction]['hard_no_hatch']['first']
                block = result.setdefault(mode,{}).setdefault(path,{})
                block[direction],data[path] = first_event(histories[k],probs[j],keys,scores[omit],
                    [g[omit,j] for g in gates],prev[omit,k,j,0],sample,omit,rows)
            for path in ('active18','active50'):
                result[mode][path][direction]['matched_vertical'] = match(data[path],data['vertical'],sample)
    if folder==PAPER:
        require(result==read(PAPER/'view_probe.json'),'Changed diagnostic')
    write(OUT/'view_probe.json',result)
    print('First-event probe checked',len(REGIMES)*len(POLICIES)*2,'settings')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local',action='store_true')
    run(OUT if parser.parse_args().local else PAPER)
