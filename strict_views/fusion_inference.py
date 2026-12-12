"""Batch inference for one observed pair, without labels or degradation identifiers."""
import numpy as np

from .protocol import read, require, digest
from .adaptive_fusion import PAPER, SPECS, decision, evidence, multiplier
from .fusion_quality import EXTENDED
from .rq4 import REGIMES


def load_router(source,fold,seed,omit=False,rule='joint',folder=PAPER):
    """Choose the same source, fold and seed as the loaded sorted gate."""
    require(rule in (*SPECS,*EXTENDED),'Unknown fusion model')
    key = f'{REGIMES[int(omit)]}_{source}_x{fold}_{seed}'
    if rule in EXTENDED:
        record = read(folder/'quality.json')
        require(record['source']==digest(folder/'fits.json'),'Different base model')
        model = record['models'][key][rule]
    else:
        model = read(folder/'fits.json')['models'][key]['models'][rule]
    return dict(omit=int(omit),rule=rule,model=model)


def fuse(router,gate_logits,old_prob,new_prob,old_support,new_support,repeated,
         old_sharpness=None,new_sharpness=None):
    """Return (accept_new, verifier_share). Share is NaN when no routing was needed.

    gate_logits is [batch, accept/keep]. Each probability and verifier support
    matrix is [batch, 5]. Pass clean-temperature logits even on degraded inputs.
    A zero probability row indicates no visible candidate. Sharpness is the
    per-frame scalar returned by fusion_quality.sharpness, in observation order.
    """
    omit = router['omit']
    n = len(gate_logits)
    require(gate_logits.shape==(n,2) and np.shape(repeated)==(n,) and
            all(m.shape==(n,5) for m in (old_prob,new_prob,old_support,new_support)),
            'Unexpected gate or candidate shape')
    g = gate_logits[:,0]-gate_logits[:,1]
    take = g>=0
    share = np.full(n,np.nan)
    old = old_prob.sum(1)>0
    new = (new_prob.sum(1)>0)&~np.asarray(repeated,bool)
    take[~old] = True
    take[~new] = False
    a,b = old_prob.argmax(1),new_prob.argmax(1)
    ids = np.flatnonzero(old&new&(a!=b)&(a>=omit)&(b>=omit))
    if len(ids):
        d,x = evidence(g[ids],old_support[ids],new_support[ids],old_prob[ids],new_prob[ids],omit)
        diff = (g[ids]>=0)!=(d>=0)
        pos = ids[diff]
        if len(pos):
            z = x[diff]
            if router['rule'] in EXTENDED:
                require(np.shape(old_sharpness)==np.shape(new_sharpness)==(n,),
                        'Image-aware routing needs both sharpness vectors')
                sharp = (np.asarray(old_sharpness)[pos]+np.asarray(new_sharpness)[pos])*.5
                require(np.isfinite(sharp).all(),'Nonfinite sharpness')
                z = np.column_stack((sharp,z))
            w = multiplier(router['model'],z)
            take[pos] = decision(g[pos],d[diff],w)
            share[pos] = w/(1+w)
    return take,share
