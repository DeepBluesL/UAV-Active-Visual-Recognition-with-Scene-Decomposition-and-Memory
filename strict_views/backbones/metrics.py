"""Paired estimands. Arrays have axes intervention, source, target, start."""
import numpy as np
from ..conflict_report import Sample
from ..protocol import HARD, SIMPLE, LABELS, CLASSES, require
from .data import TRUTH

SETS = {'masks':(5,6),'clean':(0,),'center':(5,),'corners':(6,),
        'detail':(0,1,2,3,4),'64':(1,),'32':(2,),'16':(3,),'8':(4,)}


def populations():
    return {'hard_no_hatch':Sample(HARD[LABELS[HARD-1]!=0]),
            'simple_no_hatch':Sample(SIMPLE[LABELS[SIMPLE-1]!=0]),
            'hard_all':Sample(HARD),'simple_all':Sample(SIMPLE)}


def accuracy(hit,sample,mask=True):
    return float(100*hit[:,:,sample.mask & mask].mean())


def paired_counts(d, sample, mask):
    """Form signed integer totals before dividing, so ties never count as wins."""
    valid = sample.mask & mask
    n = valid.sum(1)
    require(np.all(n > 0) and d.dtype.kind == 'i', 'Expected paired integer outcomes')
    levels, sources = d.shape[:2]
    by_source = np.where(valid, d.sum(0, dtype=np.int64), 0)
    signed = by_source.sum(2)
    grid = 100. * signed / (levels*n)
    weight = levels*sources
    totals = by_source.sum(0)
    row = sample.estimate(totals, valid)
    row['pct'] = float(row['pct']/weight)
    row['by_seed'] = [v/weight for v in row['by_seed']]
    row['ci'] = [v/weight for v in row['ci']]
    row.update(grid=grid.tolist(), positive_pairs=int((signed > 0).sum()),
               tied_pairs=int((signed == 0).sum()),
               stable=bool(min(row['by_seed']) > 0 and row['ci'][0] > 0))
    return row, totals


def compare(a,b,sample,mask=True,detail=False):
    require(a.ndim==4 and b.ndim==4 and a.shape[-2:]==sample.mask.shape
            and b.shape[-2:]==sample.mask.shape,'Unpaired axes')
    d = a.astype(np.int8)-b.astype(np.int8)
    valid = sample.mask & mask
    effect, totals = paired_counts(d, sample, mask)
    records = d[:,:,valid]
    effect.update(rescued=int((records>0).sum()),harmed=int((records<0).sum()),
                  decisions=int(records.size))
    require(abs(100*(effect['rescued']-effect['harmed'])/records.size-effect['pct'])<1e-8,
            'Incorrect correction count')
    if detail:
        weight = d.shape[0]*d.shape[1]
        by_scene = sample.by_seed(totals).sum(0)
        n = weight*sample.by_seed(valid).sum(0)
        num = np.bincount(sample.group,weights=by_scene,minlength=sample.n)
        den = np.bincount(sample.group,weights=n,minlength=sample.n)
        loo = 100*(num.sum()-num)/(den.sum()-den)
        effect.update(leave_group_out=loo.tolist(),groups=int((den>0).sum()),
                      improved_groups=int((num>0).sum()),worse_groups=int((num<0).sum()),
                      by_class={c:float(100*totals[valid&(TRUTH==i)].mean()/weight)
                                for i,c in enumerate(CLASSES) if (valid&(TRUTH==i)).any()})
    return effect


def interaction(a,b,c,d,sample,mask=True):
    """(a - b) - (c - d), matched on intervention and seed before resampling."""
    change = a.astype(np.int8)-b.astype(np.int8)-c.astype(np.int8)+d.astype(np.int8)
    return paired_counts(change,sample,mask)[0]


def take(hit,levels):
    return hit[list(levels)]
