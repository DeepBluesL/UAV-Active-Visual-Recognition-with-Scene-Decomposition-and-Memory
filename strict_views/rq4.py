"""Shared, label-free indexing for RQ4 evidence and decision replay."""
import numpy as np

from .protocol import ROOT, digest, require
from .reliability import REGIMES, PAPER as PRIOR
from .conflicts import STARTS, POLICIES, reference

OUT = ROOT/'output/rq4'
PAPER = ROOT/'docs/rq4'
SIZES = (128,64,32,16,8)
LEVELS = SIZES+('center','corners')


def inputs():
    files = ['docs/reliable_gate/'+name for name in
             ('fits.json','actions.npz','cached.npz','replay.json','cached.json')]
    files += ['strict_views/'+name+'.py' for name in
              ('rq4','reliable_fit','reliability','conflicts','conflict_fit','protocol')]
    files += ['docs/strict_views/'+name for name in ('context_edges.json','walks.npz')]
    files += ['docs/gate_transfer/'+name for name in ('decisions.npz','paths.npz')]
    files += ['docs/rq4/MECHANISM.md','docs/rq4/OCCLUSION.md']
    return {name:digest(ROOT/name) for name in files}


def pairs(histories,t):
    h = np.concatenate([history[t] for history in histories])
    i,j = np.triu_indices(h.shape[1],1)
    a,b = h[:,i],h[:,j]
    valid = (a>=0)&(b>=0)&(a!=b)
    x,y = a[valid],b[valid]
    u,v = np.searchsorted(STARTS,x),np.searchsorted(STARTS,y)
    require(np.array_equal(STARTS[u],x) and np.array_equal(STARTS[v],y)
            and np.array_equal(x//605,y//605), 'Pair outside held scene')
    return np.divmod(np.unique(u*len(STARTS)+v),len(STARTS))
