"""Evaluate the same frozen weight predictors on unseen target classifiers."""
import numpy as np

from .adaptive_fusion import (FIELDS, PENALTY, SPECS, decision, evidence, multiplier,
                              fixed_weight)
from .fusion_fit import audit, identity
from .fusion_quality import load_quality, EXTENDED
from .fusion_control import means
from .fusion_nested import load_nested
from .protocol import bands, read, require
from .rq4 import PAPER as RQ4, LEVELS, REGIMES, STARTS, POLICIES, pairs, reference
from .rq4_replay import load, simulate, history_steps, N
from .conflicts import first_labels, memory_at
from .transfer_report import path_scores

METHODS = ('gate','verifier','unit','condition','fixed',*SPECS,*EXTENDED,
           'mean_sharpness','mean_joint','nested_fixed','nested_scores','nested_joint')
L = len(LEVELS)+5


def with_mixed(data):
    # All methods see the same degraded copy of a given view, including revisits.
    start = np.random.default_rng(20261212).integers(0,5,size=N)
    levels = (start+np.arange(5)[:,None])%5
    return np.concatenate((data,data[levels,np.arange(N)]))


def decisions(records,mode,omit,source,a,b,prob,logits,scores,ratios,quality,extra,control,nested):
    """Compute all rules at potential pairs, without target labels or condition inputs to routers."""
    po,pn = prob[a],prob[b]
    old,new = po.argmax(1),pn.argmax(1)
    eligible = (po.sum(1)>0)&(pn.sum(1)>0)&(old!=new)&(old>=omit)&(new>=omit)
    base = logits[...,0]>=logits[...,1]
    table = {name:np.broadcast_to(base,(L,*base.shape)).copy() for name in METHODS}
    weights = np.full((2,L,*base.shape),np.nan,np.float32)
    for f in range(3):
        select = np.flatnonzero(eligible&bands('x',f)[1][STARTS[a]%605])
        if not len(select):
            continue
        u,v = a[select],b[select]
        require(bands('x',f)[1][STARTS[v]%605].all(),'Cross-band pair')
        for s in range(3):
            key = f'{mode}_{source}_x{f}_{s+42}'
            record = records[key]
            accept,keep = logits[s,select].T
            g = accept-keep
            for i in range(L):
                d,x = evidence(g,scores[i,u],scores[i,v],po[select],pn[select],omit)
                ix = i,s,select
                table['verifier'][ix] = d>=0
                table['unit'][ix] = accept+d>=keep
                if i<len(LEVELS):
                    table['condition'][ix] = accept+d*ratios[i,u]>=keep
                table['fixed'][ix] = decision(g,d,fixed_weight(record))
                table['nested_fixed'][ix] = decision(g,d,fixed_weight(nested[key]))
                # All multipliers are positive. Only opposing signs can change the gate action.
                disagree = (g>=0)!=(d>=0)
                sharp = (quality[i,u]+quality[i,v])*.5
                expanded = np.column_stack((sharp[disagree],x[disagree]))
                mean_input = expanded.copy()
                mean_input[:,0] = ((control[i,u]+control[i,v])*.5)[disagree]
                checks = dict(mean_sharpness=extra[key]['sharpness'],mean_joint=extra[key]['joint'],
                              nested_scores=nested[key]['scores'],nested_joint=nested[key]['joint'])
                for name,model in (record['models']|extra[key]|checks).items():
                    features = x[disagree]
                    if name in EXTENDED or name=='nested_joint':
                        features = expanded
                    if name.startswith('mean_'):
                        features = mean_input
                    w = multiplier(model,features)
                    table[name][i,s,select[disagree]] = decision(g[disagree],d[disagree],w)
                    if name in ('adaptive','joint'):
                        weights[int(name=='joint'),i,s,select[disagree]] = w/(1+w)
    require((np.isfinite(weights)==(table['gate']!=table['verifier'])).all(),
            'Disagreement coverage differs')
    return np.concatenate(list(table.values())),weights


def first_weights(h,step,supported,ops,keys,weights):
    """Use actual pre-conflict memory from the shared gate updates."""
    rows = np.flatnonzero(supported)
    w = np.full((2,L,3,N),np.nan,np.float32)
    for s in range(3):
        before = memory_at(h,ops[s],step)[rows]
        after = h[rows,step[rows]]
        ids = np.searchsorted(STARTS,before)*N+np.searchsorted(STARTS,after)
        loc = np.searchsorted(keys,ids)
        require(np.array_equal(keys[loc],ids),'Missing first pair')
        w[:,:,s,rows] = weights[:,:,s,loc]
    return w


def replay(folder):
    fits = read(folder/'fits.json')
    audit(fits['oof'])
    require(fits['source']==identity() and fits['fields']==list(FIELDS)
            and fits['penalty']==PENALTY and len(fits['models'])==36,'Model identity mismatch')
    scores,ratios,_,gates,prev,_ = load(RQ4)
    quality,extra = load_quality(folder)
    nested = load_nested(folder)
    quality = with_mixed(quality)
    histories,probs,_ = reference()
    ab = [pairs(histories,t) for t in range(3)]
    for omit,mode in enumerate(REGIMES):
        extended = with_mixed(scores[omit])
        control = with_mixed(means(folder,mode))
        for j,prob in enumerate(probs):
            direction,source = ('18to50','18') if j else ('50to18','50')
            tables = [decisions(fits['models'],mode,omit,source,a,b,prob[t],gates[t][omit,j],
                                extended,ratios[omit],quality,extra,control,nested)
                      for t,(a,b) in enumerate(ab)]
            for k,h in enumerate(histories):
                _,q,valid,conflict = path_scores(h,prob)
                _,step,old,new = first_labels(h,q)
                supported = conflict&(old>=omit)&(new>=omit)
                final,first,weights = [],[],[]
                for t,(a,b) in enumerate(ab):
                    keys = a*N+b
                    steps = history_steps(h[t],q[t],valid[t],keys)
                    choices,w = tables[t]
                    last,event,ops = simulate(choices,h[t],q[t],steps,step[t],
                                              [0,METHODS.index('condition')*L])
                    require(np.array_equal(ops,prev[omit,k,j,[0,2],:,t]),
                            'Archived gate or clean fusion changed')
                    weights.append(first_weights(h[t],step[t],supported[t],ops[0],keys,w))
                    final.append(last)
                    first.append(event)
                def pack(items):
                    z = np.stack(items,2).reshape(len(METHODS),L,3,3,N)
                    return dict(zip(METHODS,z))
                w = np.stack(weights,3)
                initial = pack(first)
                require((np.isfinite(w)==(initial['gate']!=initial['verifier'])).all(),
                        'Pre-conflict memory differs')
                yield mode,POLICIES[k],direction,pack(final),initial,w,supported,old,new
