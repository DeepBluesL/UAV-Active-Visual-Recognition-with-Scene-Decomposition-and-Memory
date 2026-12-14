"""Label-free replay of the two-proposal readout. Each method maintains its own view."""
import numpy as np
from ..adaptive_fusion import decision, evidence, fixed_weight, multiplier
from ..conflicts import first_labels
from ..rq4_replay import history_steps, simulate
from ..transfer_report import path_scores
from .common import SEEDS, V1, MODELS, SCALES, bands, require
from .data import N, STARTS, DIRECTIONS, REGIMES, POLICIES

RULES = ('gate','verifier','unit','fixed','adaptive','joint')
BASIC = RULES[:3]
MASKED = (0,5,6)


def primary_choices(raw,old,new,po,pn,omit):
    """Votes on visible, distinct, supported proposals. Preserve legacy float32 order."""
    ix = np.arange(len(po))
    avg = .5*(old+new)
    d = avg[ix,pn.argmax(1)]-avg[ix,po.argmax(1)]
    accept,keep = raw.transpose(2,0,1)
    return d,accept+d>=keep


def votes(a,b,prob,gate,scores,omit,models=None,mode=None,source=None,quality=None):
    # The gate also controls same-label updates, which can change later memory.
    rules = BASIC if models is None else RULES
    shape = (len(rules),len(scores),3,len(a))
    keep_gate = gate[...,0]>=gate[...,1]
    table = np.broadcast_to(keep_gate,shape).copy()
    labels = np.where(prob.sum(1)>0,prob.argmax(1),-1)
    eligible = (labels[a]!=labels[b])&(labels[a]>=omit)&(labels[b]>=omit)
    for f in range(3):
        band = bands('x',f)[1]
        rows = np.flatnonzero(eligible&band[STARTS[a]%605])
        u,v = a[rows],b[rows]
        require(band[STARTS[v]%605].all(),'Cross-fold pair')
        po,pn = prob[u],prob[v]
        raw = gate[:,rows]
        for i,level in enumerate(scores):
            old,new = level[u],level[v]
            margin,take = primary_choices(raw,old,new,po,pn,omit)
            table[1,i][:,rows] = margin>=0
            table[2,i][:,rows] = take
            if models is None:
                continue
            q = .5*(quality[i,u]+quality[i,v])
            for s,seed in enumerate(SEEDS):
                model = models[f'{mode}_{source}_x{f}_{seed}']
                g = raw[s,:,0]-raw[s,:,1]
                d,x = evidence(g,old,new,po,pn,omit)
                require(np.array_equal(margin,d),'Pair margin mismatch')
                sel = (g>=0)!=(d>=0)
                table[3,i,s,rows] = decision(g,d,fixed_weight(model))
                fits = model.get('models',model)
                for dest,key,design in [(4,'adaptive',x[sel]),(5,'joint',np.column_stack((q[sel],x[sel])))]:
                    fit = fits.get(key,fits.get('scores'))
                    w = multiplier(fit,design)
                    table[dest,i,s,rows[sel]] = decision(g[sel],d[sel],w)
    return table.reshape(-1,3,len(a))


class Paths:
    def __init__(self,history,prob,pairs):
        self.history = history
        self.prob = prob
        self.keys = [a*N+b for a,b in pairs]
        _,self.labels,self.valid,self.conflict = path_scores(history,prob)
        _,self.step,self.old,self.new = first_labels(history,self.labels)
        self.steps = [history_steps(history[t],self.labels[t],self.valid[t],key)
                      for t,key in enumerate(self.keys)]

    def replay(self,tables,rules,levels,ref=None,check_v1=False):
        last,first = [],[]
        checks = [0,2*levels] if check_v1 else [0]
        for t,table in enumerate(tables):
            final,event,ops = simulate(table,self.history[t],self.labels[t],
                                       self.steps[t],self.step[t],checks)
            if ref is not None:
                require(np.array_equal(ops,ref[[0,2] if check_v1 else [0],:,t]),
                        'Upstream gate or V1 clean actions changed')
            last.append(final)
            first.append(event)
        def pack(seq):
            z = np.stack(seq,axis=2).reshape(len(rules),levels,3,3,N)
            return dict(zip(rules,z))
        return pack(last),pack(first)


def verifier_replays(study):
    for omit,mode in enumerate(REGIMES):
        for j,prob in enumerate(study.prob):
            source = '18' if j else '50'
            paths = [Paths(h,prob,study.pairs) for h in study.history]
            for scale_idx,scale in enumerate(SCALES):
                predictions = [{} for path in paths]
                for name in ((V1,*MODELS) if scale_idx==0 else MODELS):
                    if name==V1:
                        scores,models = study.v1[omit],study.v1fits
                    else:
                        scores = study.scores[name][scale_idx,omit]
                        models = study.fits[name+'_'+scale]['routers']
                    tables = [votes(a,b,prob[t],study.gates[t][omit,j],scores,omit,
                                    models,mode,source,study.q)
                              for t,(a,b) in enumerate(study.pairs)]
                    for k,path in enumerate(paths):
                        ref = study.prev[omit,k,j]
                        final,_ = path.replay(tables,RULES,len(scores),ref,name==V1)
                        predictions[k][name] = final
                for k,p in enumerate(predictions):
                    yield mode,scale,POLICIES[k],DIRECTIONS[j],p
