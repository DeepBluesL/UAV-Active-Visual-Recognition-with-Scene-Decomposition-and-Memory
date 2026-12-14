"""Explicit five-way and proposal-restricted readouts with identical evidence."""
import numpy as np
from .common import require
from .data import STARTS, TRUTH
from .metrics import compare,accuracy


class Visits:
    """A visit can contribute once, and only if the UAV actually observed the target."""
    def __init__(self,path):
        self.valid = path.valid
        self.ids = np.searchsorted(STARTS,np.maximum(path.history,0))
        self.count = self.valid.sum(2)
        self.mask = self.count>0
        self.last = self.valid.shape[2]-1-self.valid[:,:,::-1].argmax(2)
        self.proposed = np.stack([((path.labels==c)&self.valid).any(2) for c in range(5)],-1)
        probs = path.prob[np.arange(3)[:,None,None],self.ids]
        self.logp = self.mean(np.log(np.maximum(probs.astype(float),1.e-12)))
        self.up = self.decide(self.mean(probs))
        self.initial = path.labels[:,:,0]
        self.latest = np.where(self.mask,self.pick_last(path.labels),-1)
        self.conflict = path.conflict
        require(np.array_equal(self.proposed.any(2),self.mask),'Missing proposal')
        require(np.array_equal(self.proposed.sum(2)>1,path.conflict),'Bad conflict set')

    def pick_last(self,x):
        return x[np.arange(3)[:,None],np.arange(x.shape[1]),self.last]

    def mean(self,x):
        total = np.where(self.valid[...,None],x,0).sum(2,dtype=float)
        return total/np.maximum(self.count,1)[...,None]

    def decide(self,x):
        return np.where(self.mask,x.argmax(2),-1).astype(np.int8)

    def pool(self,score):
        """The only change between restricted and open is the label support."""
        logits = score[self.ids]
        mean = self.mean(logits)
        restricted = np.where(self.proposed,mean,-np.inf)
        return dict(last_verifier=self.decide(self.pick_last(logits)),
                    restricted=self.decide(restricted),open=self.decide(mean),
                    combined=self.decide(mean+self.logp))

    def truth_available(self):
        # Called only after constructing the label-free candidate set.
        return self.proposed[:,np.arange(len(TRUTH)),TRUTH]


def hit_array(z):
    return (z==TRUTH)[None,None]


def pool_summary(visits,decisions,unit,sample,detail=False):
    hit = {k:hit_array(v) for k,v in decisions.items()}
    oracle = visits.truth_available()
    require(not (hit['restricted']&~oracle).any() and not (unit&~oracle).any(),
            'A selection rule escaped the observed proposal set')
    has = sample.mask&oracle
    absent = sample.mask&~oracle
    opened = hit['open'][0,0]
    limited = hit['restricted'][0,0]
    rescued = int((opened&~limited&absent).sum())
    harmed = int((~opened&limited&has).sum())
    require(not (opened&~limited&has).any(),'Expansion changed the ranking inside coverage')
    result = dict(accuracy={k:accuracy(v,sample) for k,v in hit.items()},
                  open_vs_restricted=compare(hit['open'],hit['restricted'],sample,detail=detail),
                  open_vs_last=compare(hit['open'],hit['last_verifier'],sample),
                  open_vs_unit=compare(hit['open'],unit,sample),
                  combined_vs_open=compare(hit['combined'],hit['open'],sample),
                  open_vs_upstream_mean=compare(hit['open'],hit_array(visits.up),sample),
                  restricted_vs_unit=compare(hit['restricted'],unit,sample),
                  missing=int(absent.sum()),observed=int(has.sum()),
                  rescued_outside=rescued,harmed_inside=harmed)
    delta = result['open_vs_restricted']
    require(delta['rescued']==rescued and delta['harmed']==harmed,'Coverage attribution mismatch')
    return result
