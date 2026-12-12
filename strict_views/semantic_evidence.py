"""Additional disagreement signals from already observed candidates and crop maps."""
import numpy as np

from .protocol import ROOT, require
from .adaptive_fusion import evidence, decision, multiplier
from .rq4 import LEVELS

OUT = ROOT/'output/semantic_evidence'
PAPER = ROOT/'docs/semantic_evidence'
CONDITIONS = LEVELS+('top','bottom','left','right')
SUBSETS = ('base','S','V','C','SV','SC','VC','SVC')
FIELDS = {
    'S':('support_fraction','min_support_fraction','spread','central_support'),
    'V':('both_vote','opposite_margin','weaker_outside_gap','detail_alignment'),
    'C':('pair_odds','rival_rank','rival_is_second','pair_mass')}
RULES = (*SUBSETS,'gate','verifier','unit','odds','wrong_map','fixed','sharp')
CENTER = [5,6,9,10]


def subset(blocks,name):
    return np.column_stack([blocks['base']]+[blocks[k] for k in 'SVC' if k in name])


def contrast_map(frame,a,b):
    score,_,residual,scale = frame
    ix = np.arange(len(a))
    r = (residual[ix,:,b].astype(float)-residual[ix,:,a])*scale[:,None]
    # Remove tiny quantization drift. Keep the exact archived frame margin.
    return r-r.mean(1,keepdims=True)+(score[ix,b]-score[ix,a])[:,None]


def spatial(old,new,a,b,sign):
    u,v = [contrast_map(frame,a,b)*sign[:,None] for frame in (old,new)]
    frac_u,frac_v = (u>0).mean(1),(v>0).mean(1)
    spread = np.log1p(.5*(u.std(1)+v.std(1)))
    avg = (u+v)*.5
    return np.column_stack(((frac_u+frac_v)*.5,np.minimum(frac_u,frac_v),spread,
                            avg[:,CENTER].mean(1)-avg.mean(1)))


def signals(g,old,new,po,pn,omit,wrong=False):
    """Views are (clean-temperature scores, sharpness, int8 map residual, quantization step)."""
    a,b = po.argmax(1),pn.argmax(1)
    ix = np.arange(len(a))
    d,x = evidence(g,old[0],new[0],po,pn,omit)
    sign = np.where(d>=0,1.,-1.)
    out = {'base':np.column_stack(((old[1]+new[1])*.5,x))}
    out['S'] = spatial(old,new,a,b,sign)
    winner = np.where(d>=0,b,a)
    def outsider(scores):
        other = scores.copy()
        other[:,:omit] = -np.inf
        other[ix,a] = other[ix,b] = -np.inf
        return other
    u,v = [sign*(m[ix,b]-m[ix,a]) for m in (old[0],new[0])]
    gap = [m[ix,winner]-outsider(m).max(1) for m in (old[0],new[0])]
    out['V'] = np.column_stack(((u>=0)&(v>=0),np.where(d>=0,u,v),
                                np.minimum(*gap),np.tanh(old[1]-new[1])*(u-v)))
    def rival(p,own,other):
        m,r = p[ix,own],p[ix,other]
        rank = (p>r[:,None]).sum(1)
        return np.log(np.maximum(r,1e-8))-np.log(np.maximum(m,1e-8)),rank,m+r
    x1,r1,m1 = rival(po,a,b)
    x2,r2,m2 = rival(pn,b,a)
    odds = x1-x2
    out['C'] = sign[:,None]*np.column_stack((odds,r2-r1,(r1==1).astype(int)-(r2==1),m1-m2))
    if wrong:
        # Swap only spatial residuals; retain the actual proposals and their exact margins.
        other = outsider(old[0]+new[0]).argsort(1)[:,-2:]
        altered = []
        for z in (old,new):
            residual = z[2].copy()
            residual[ix,:,a] = z[2][ix,:,other[:,0]]
            residual[ix,:,b] = z[2][ix,:,other[:,1]]
            altered.append((z[0],z[1],residual,z[3]))
        out['wrong'] = spatial(*altered,a,b,sign)
    require(all(np.isfinite(t).all() for t in out.values()),'Bad feature')
    return d,odds,out


def resolve(g,old,new,po,pn,omit,models,constant,sharp):
    """Score supported distinct proposals without seeing scene or intervention IDs."""
    d,odds,blocks = signals(g,old,new,po,pn,omit,True)
    votes = {'gate':g>=0,'verifier':d>=0,'unit':g.astype(float)+d>=0,
             'odds':odds>=0,'fixed':decision(g,d,constant)}
    for name in SUBSETS:
        w = multiplier(models[name],subset(blocks,name))
        votes[name] = decision(g,d,w)
    votes['sharp'] = decision(g,d,multiplier(sharp,blocks['base']))
    blocks['S'] = blocks['wrong']
    votes['wrong_map'] = decision(g,d,multiplier(models['SVC'],subset(blocks,'SVC')))
    return votes
