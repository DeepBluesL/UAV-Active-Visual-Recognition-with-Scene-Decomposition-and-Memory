"""Frozen proposal replay plus matched one-sided first-conflict probes."""
from pathlib import Path
import numpy as np
from .semantic_evidence import CONDITIONS, RULES as PRIMARY, PAPER, resolve, SUBSETS
from .semantic_fit import sources
from .adaptive_fusion import PAPER as PARENT, fixed_weight
from .fusion_nested import load_nested
from .fusion_quality import load_quality
from .rq4 import STARTS, REGIMES, POLICIES, PAPER as RQ4, pairs, reference
from .rq4_replay import load, simulate, history_steps, N
from .protocol import digest, read, require, bands
from .transfer_report import path_scores
from .conflicts import first_labels, memory_at

RULES = (*PRIMARY,*('aug_'+name for name in SUBSETS))
CENTRE = CONDITIONS.index('center')
CASES = [(i,i) for i in range(len(CONDITIONS))]+[(CENTRE,0),(0,CENTRE)]
L = len(CASES)


def inputs(folder):
    log = read(folder/'manifest.json')
    records = read(folder/'models.json')
    train = read(folder/'train.json')
    extra = read(folder/'exposure.json')
    require(extra['primary']==digest(folder/'models.json')
            and extra['code']==digest(Path(__file__).with_name('semantic_exposure.py'))
            and extra['plan']==digest(PAPER/'EXPOSURE.md')
            and extra['models'].keys()==records['models'].keys(),'Wrong exposure fits')
    require(log['levels']==list(CONDITIONS) and log['models']==digest(folder/'models.json')
            and records['train']==digest(folder/'train.json') and records['source']==sources()
            and log['sha256']==digest(folder/'maps.npz') and log['code']==train['code']
            and log['plan']==digest(PAPER/'PLAN.md') and log['nested']==digest(PARENT/'nested.json')
            and max(log['error'],log['parent_error'],train['error'],train['projection_error'])<1e-4,
            'Spatial support records failed audit')
    score,_,_,gate,prev,_ = load(RQ4)
    clarity,extras = load_quality(PARENT)
    nested = load_nested(PARENT)
    with np.load(folder/'maps.npz',allow_pickle=False) as z:
        score = np.concatenate((score,z['scores']),1)
        clarity = np.concatenate((clarity,z['clarity']))
        code,scale = z['residual'],z['scale']
    require(code.shape==(2,len(CONDITIONS),N,16,5) and code.dtype==np.int8
            and scale.shape==code.shape[:3] and np.isfinite(scale).all()
            and np.isfinite(score).all() and np.isfinite(clarity).all(),'Bad activation packet')
    return score,clarity,code,scale,gate,prev,records['models'],nested,extras,extra['models']


def table_for_pairs(a,b,prob,gates,features,models,mode,source,omit):
    po,pn = prob[a],prob[b]
    u,v = po.argmax(1),pn.argmax(1)
    supported = (po.sum(1)>0)&(pn.sum(1)>0)&(u!=v)&(u>=omit)&(v>=omit)
    table = np.broadcast_to(gates[...,0]>=gates[...,1],
                            (len(RULES),L,3,len(a))).copy()
    fits,nested,extras,augmented = models
    for f in range(3):
        valid = bands('x',f)[1]
        rows = np.flatnonzero(supported&valid[STARTS[a]%605])
        require(valid[STARTS[b[rows]]%605].all(),'Pair outside fold')
        for i,(left,right) in enumerate(CASES):
            old = tuple(x[left,a[rows]] for x in features)
            new = tuple(x[right,b[rows]] for x in features)
            for s in range(3):
                key = f'{mode}_{source}_x{f}_{42+s}'
                accept,keep = gates[s,rows].T
                args = accept-keep,old,new,po[rows],pn[rows],omit
                controls = fixed_weight(nested[key]),extras[key]['sharpness']
                votes = resolve(*args,fits[key],*controls)
                aug = resolve(*args,augmented[key],*controls)
                votes.update(('aug_'+name,aug[name]) for name in SUBSETS)
                avg = (old[0]+new[0])*.5
                ix = np.arange(len(rows))
                votes['unit'] = accept+(avg[ix,v[rows]]-avg[ix,u[rows]])>=keep
                for r,name in enumerate(RULES):
                    table[r,i,s,rows] = votes[name]
    return table.reshape(-1,3,len(a))


def first_votes(history,step,eligible,ops,old,new,scores):
    """Each view votes independently between the same two upstream proposals."""
    rows = np.flatnonzero(eligible)
    out = np.full((2,L,3,N),-1,np.int8)
    for s in range(3):
        prev = memory_at(history,ops[s],step)[rows]
        curr = history[rows,step[rows]]
        a,b = old[rows],new[rows]
        for j,ids in enumerate((prev,curr)):
            view = np.searchsorted(STARTS,ids)
            for i,pair in enumerate(CASES):
                p = scores[pair[j]]
                out[j,i,s,rows] = np.where(p[view,b]>=p[view,a],b,a)
    return out


def replay(folder):
    scores,q,code,scale,gates,prev,*models = inputs(folder)
    histories,probs,_ = reference()
    pairs_by_seed = [pairs(histories,t) for t in range(3)]
    for omit,mode in enumerate(REGIMES):
        features = scores[omit],q,code[omit],scale[omit]
        for j,prob in enumerate(probs):
            direction,source = ('18to50','18') if j else ('50to18','50')
            tables = [table_for_pairs(a,b,prob[t],gates[t][omit,j],features,models,mode,source,omit)
                      for t,(a,b) in enumerate(pairs_by_seed)]
            for k,h in enumerate(histories):
                _,labels,valid,conflict = path_scores(h,prob)
                _,step,u,v = first_labels(h,labels)
                supported = conflict&(u>=omit)&(v>=omit)
                final,events,frames = [],[],[]
                for t,(a,b) in enumerate(pairs_by_seed):
                    checks = [RULES.index(rule)*L for rule in ('gate','unit')]
                    steps = history_steps(h[t],labels[t],valid[t],a*N+b)
                    last,first,ops = simulate(tables[t],h[t],labels[t],steps,step[t],checks)
                    require(np.array_equal(ops,prev[omit,k,j,[0,2],:,t]),'Old actions changed')
                    frames.append(first_votes(h[t],step[t],supported[t],ops[0],u[t],v[t],scores[omit]))
                    final.append(last)
                    events.append(first)
                def pack(values):
                    return dict(zip(RULES,np.stack(values,2).reshape(len(RULES),L,3,3,N)))
                yield mode,POLICIES[k],direction,pack(final),pack(events),np.stack(frames,3),supported,u,v
