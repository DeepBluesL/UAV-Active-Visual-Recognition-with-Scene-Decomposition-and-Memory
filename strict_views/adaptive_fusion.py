"""Positive verifier multipliers fitted only when the gate and verifier disagree."""
import numpy as np
from .protocol import ROOT, require

OUT = ROOT/'output/adaptive_fusion'
PAPER = ROOT/'docs/adaptive_fusion'
FIELDS = ('gate_strength','verifier_strength','outside_gap','upstream_confidence',
          'opposition','view_inconsistency','proposal_alignment')
SPECS = {'intercept':0,'reliability':4,'adaptive':len(FIELDS)}
PENALTY = .005
# Ties in accuracy favor the grid value nearest 1, then the smaller value.
GRID = sorted(2.**np.arange(-6,6.01,.25),key=lambda w:(abs(np.log2(w)),w))+[0.,np.inf]


def evidence(g,old,new,po,pn,omit):
    """All arguments except omit are on supported, distinct, visible proposals."""
    a,b = po.argmax(1),pn.argmax(1)
    ix = np.arange(len(g))
    require(((a!=b)&(a>=omit)&(b>=omit)).all(),'Unsupported candidate')
    score = (old+new)*.5
    d = score[ix,b]-score[ix,a]
    sign = np.where(d>=0,1.,-1.)
    outside = score.copy()
    outside[:,:omit] = -np.inf
    outside[ix,a] = outside[ix,b] = -np.inf
    gap = np.maximum(score[ix,a],score[ix,b])-outside.max(1)
    u,v = old[ix,b]-old[ix,a],new[ix,b]-new[ix,a]
    p,q = po[ix,a],pn[ix,b]
    x = np.column_stack((np.log1p(np.abs(g)),np.log1p(np.abs(d)),gap,(p+q)*.5,
                         np.minimum(np.tanh(np.abs(g)*.5),np.tanh(np.abs(d)*.5)),
                         np.abs(u-v)/(1+np.abs(u)+np.abs(v)),sign*(q-p)))
    require(np.isfinite(x).all(),'Nonfinite evidence')
    return d,x


def logistic(x,y,offset,mass):
    """Small ridge-penalized logistic model with fixed log-margin offset."""
    mass = mass/mass.sum()
    mu = mass@x
    sd = np.sqrt(mass@((x-mu)**2)).clip(min=1.e-6)
    design = np.column_stack((np.ones(len(y)),(x-mu)/sd))
    coef = np.zeros(design.shape[1])
    ridge = np.r_[0.,np.full(x.shape[1],PENALTY)]
    require(0<mass@y<1,'Missing disagreement outcome')
    def objective(c):
        z = offset+design@c
        return mass@(np.logaddexp(0,z)-y*z)+.5*ridge@(c*c)
    for _ in range(60):
        z = offset+design@coef
        p = 1/(1+np.exp(-np.clip(z,-60,60)))
        grad = design.T@(mass*(p-y))+ridge*coef
        if np.abs(grad).max()<1.e-8:
            break
        h = design.T@((mass*p*(1-p))[:,None]*design)+np.diag(ridge)
        step = np.linalg.solve(h,grad)
        base = objective(coef)
        for _ in range(32):
            if objective(coef-step)<=base:
                break
            step *= .5
        coef -= step
    require(np.abs(grad).max()<1.e-7,'Router did not converge')
    return dict(mu=mu.tolist(),sd=sd.tolist(),coef=coef.tolist())


def multiplier(model,x):
    n = len(model['mu'])
    z = (x[:,:n]-model['mu'])/model['sd']
    coef = np.asarray(model['coef'])
    # A short sum avoids spawning threaded BLAS jobs for every small replay block.
    return np.exp(np.clip(coef[0]+(z*coef[1:]).sum(1),-20,20))


def decision(g,d,w):
    if np.isscalar(w) and np.isposinf(w):
        return d>=0
    return g.astype(float)+w*d.astype(float)>=0


def fit_router(g,d,x,y,condition):
    """Rows are held-out single moves. y is one when the new label is correct."""
    sizes,n = np.unique(condition,return_counts=True)
    require(len(sizes)==3 and len(set(n))==1 and len(y)==len(g),'Unpaired training levels')
    different = (g>=0)!=(d>=0)
    require(different.any(),'No informative disagreement')
    g,d,x,y,c = [a[different] for a in (g,d,x,y,condition)]
    wins = (d>=0)==y
    # Same original number of pairs per level. Rows where the branches agree
    # add the same constant to all grid accuracies and do not affect the argmax.
    acc = np.array([(decision(g,d,w)==y).mean() for w in GRID])
    best = float(GRID[acc.argmax()])
    offset = np.log(np.maximum(np.abs(d.astype(float)),1e-10))-np.log(
             np.maximum(np.abs(g.astype(float)),1e-10))
    mass = np.ones(len(y),float)
    models = {name:logistic(x[:,:width],wins,offset,mass) for name,width in SPECS.items()}
    return dict(fixed=best if np.isfinite(best) else 'V',models=models,
                pairs=int(n[0]),disagreements=[int((c==k).sum()) for k in sizes],
                verifier_wins=[int(wins[c==k].sum()) for k in sizes],
                grid_correct=np.rint(acc*len(y)).astype(int).tolist())


def fixed_weight(record):
    return np.inf if record['fixed']=='V' else float(record['fixed'])
