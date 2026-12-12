"""NumPy replay for every reachable memory pair, including same-label updates."""
import numpy as np

from .protocol import digest, read, require, bands
from .rq4 import (LEVELS, PAPER, PRIOR, STARTS, REGIMES, inputs, pairs, reference)
from .transfer_report import path_scores
from .conflicts import first_labels

SCALES = (.25,.5,1.,2.,4.)
N = len(STARTS)


def load(folder):
    log = read(folder/'manifest.json')
    require(log['inputs']==inputs() and log['levels']==list(LEVELS)
            and log['code']==digest(PAPER.parents[1]/'strict_views/rq4_fit.py')
            and log['plan']==digest(PAPER/'PLAN.md')
            and log['sha256']==digest(folder/'evidence.npz'), 'RQ4 provenance mismatch')
    fit = read(PRIOR/'fits.json')
    ratios = np.full((2,len(LEVELS),N),np.nan,np.float32)
    for omit,mode in enumerate(REGIMES):
        for f in range(3):
            key = f'{mode}_x{f}'
            cal,old = log['calibration'][key],fit['support'][key]
            beta = np.asarray(cal['beta'])
            require(cal['n']==old['n'] and cal['groups']==old['crop']['groups']
                    and cal['correct'][0]==old['crop']['oof_correct']
                    and np.isclose(beta[0],old['crop']['inverse_temperature'],rtol=1e-5)
                    and (beta>0).all(), 'Calibration mismatch')
            ratios[omit][:,bands('x',f)[1][STARTS%605]] = (beta/beta[0])[:,None]
    with np.load(folder/'evidence.npz') as z:
        scores = z['scores']
        gates = [z[f'g{i}'] for i in range(3)]
    with np.load(PRIOR/'actions.npz') as z:
        prev = z['ops'][:,:,:,[1,5,9]]
        clean = z['support'][:,:,:5]
    with np.load(PRIOR/'cached.npz') as z:
        cached = z['support']
        old = z['ops'][:,:,:,[0,2]]
    require(scores.shape==(2,len(LEVELS),N,5) and np.array_equal(clean,scores[:,0])
            and np.isfinite(scores).all() and np.isfinite(ratios).all(),'Bad verifier inputs')
    return scores,ratios,cached,gates,prev,old


def choices(g, before, after, supports, ratios, cached, omit):
    """Return accept flags [rule, source, directed pair] in float32 comparison order."""
    a,b = before,after
    eligible = (a!=b)&(a>=omit)&(b>=omit)
    accept,keep = g[...,0],g[...,1]
    gate = accept>=keep
    out = {'gate':gate}
    ix = np.arange(len(a))

    def add(key,margin):
        out[key] = np.where(eligible,accept+margin>=keep,gate)

    def matched(name,score,scale):
        d = score[ix,b]-score[ix,a]
        out['v'+name] = np.where(eligible,d>=0,gate)
        add('f'+name,d*scale)
        return d

    for i,side in enumerate(LEVELS):
        margin = matched(str(side),supports[i],ratios[i])
        if i==0:
            clean = margin
            for scale in SCALES:
                if scale!=1:
                    add('scale'+str(scale),margin*scale)
        else:
            add('raw'+str(side),margin)
        if side==16:
            weak = margin*ratios[i]
            add('weak_sign',np.where(weak>=0,np.abs(clean),-np.abs(clean)))
            add('weak_size',np.where(clean>=0,np.abs(weak),-np.abs(weak)))
    matched('Cached',cached,1)
    for name in ('128','Cached'):
        out['latest'+name] = (a==b)|out['v'+name]
    return tuple(out),np.stack(list(out.values()))


def pair_table(a,b,prob,gate,scores,ratios,cached,omit):
    require(gate.shape==(3,len(a),2) and np.isfinite(gate).all(), 'Gate shape changed')
    require(np.array_equal(ratios[:,a],ratios[:,b]),'Cross-band score comparison')
    labels = prob.argmax(-1)
    names,accept = choices(gate,labels[a],labels[b],(scores[:,a]+scores[:,b])*.5,
                           ratios[:,a],(cached[a]+cached[b])*.5,omit)
    return names,accept


def history_steps(history, q, valid, pair_id):
    """Lookup by previous visit position, independently of which rule held it."""
    ids = np.searchsorted(STARTS,np.maximum(history,0))
    steps = []
    for i in range(1,6):
        rows = np.flatnonzero(valid[:,i])
        a,b = ids[rows,:i],ids[rows,i,None]
        keys = a*N+b
        where = np.searchsorted(pair_id,keys)
        require(np.array_equal(pair_id[where],keys),'Missing directed pair')
        steps.append((rows,where,~(q[rows,:i]>=0).any(1)))
    return steps


def simulate(accept, history, q, steps, first, checks):
    """Recompute memory after each action. Never assume a shared final candidate."""
    memory = np.zeros((*accept.shape[:2],len(history)),np.int8)
    first_choice = np.full_like(memory,-1)
    logged = np.broadcast_to(np.where(history[:,1:]>=0,1,-1).astype(np.int8),
                             (len(checks),accept.shape[1],len(history),5)).copy()
    src = np.arange(accept.shape[1])[None,:,None]
    method = np.arange(len(accept))[:,None,None]
    for i,(rows,lookup,force) in enumerate(steps,1):
        old = memory[...,rows]
        pair = lookup[np.arange(len(rows)),old]
        take = accept[method,src,pair] | force
        memory[...,rows] = np.where(take,i,old)
        logged[:,:,rows,i-1] = ~take[checks]
        event = rows[first[rows]==i]
        first_choice[...,event] = memory[...,event]
    idx = np.arange(len(history))
    chosen = np.where(first_choice>=0,q[idx,first_choice],-1)
    return q[idx,memory].astype(np.int8),chosen.astype(np.int8),logged


def replay(folder):
    scores,ratios,cached,gates,prev,old = load(folder)
    histories,probs,_ = reference()
    ab = [pairs(histories,t) for t in range(3)]
    for j,prob in enumerate(probs):
        direction = '18to50' if j else '50to18'
        for k,h in enumerate(histories):
            _,q,valid,conflict = path_scores(h,prob)
            _,first,earlier,later = first_labels(h,q)
            steps = [history_steps(h[t],q[t],valid[t],a*N+b) for t,(a,b) in enumerate(ab)]
            for omit,mode in enumerate(REGIMES):
                final,initial = [],[]
                for t,(a,b) in enumerate(ab):
                    names,table = pair_table(a,b,prob[t],gates[t][omit,j],scores[omit],
                                             ratios[omit],cached[omit],omit)
                    checks = [names.index(m) for m in
                              ('gate','latest128','f128','latestCached','fCached')]
                    last,at_first,ops = simulate(table,h[t],q[t],steps[t],first[t],checks)
                    parent = np.concatenate([prev[omit,k,j,:,:,t],old[omit,k,j,:,:,t]])
                    require(np.array_equal(ops,parent),
                            f'Archived actions differ: {mode} {k} {j} {t} {np.count_nonzero(ops!=parent)}')
                    final.append(last)
                    initial.append(at_first)
                supported = conflict & (earlier>=omit) & (later>=omit)
                yield mode,k,direction,dict(zip(names,np.stack(final,2))),dict(
                    zip(names,np.stack(initial,2))),q,supported,earlier,later
