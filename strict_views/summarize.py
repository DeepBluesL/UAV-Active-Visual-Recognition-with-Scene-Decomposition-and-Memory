"""Count paired outcomes from the compact packet, without images or neural weights."""
import argparse
from pathlib import Path
import numpy as np

from .protocol import (DOCS, OUT, TEST, SIMPLE, HARD, LABELS, CLASSES, SEEDS,
                       components, digest, read, require, write)

METHODS = ('xyz','geometry','crop','frame','fusion','aug_geometry','aug_crop',
           'aug_fusion','fusion_crop_only_noise','fusion_coords_only_noise')
RUNS = tuple(f'{mode}_{s}' for mode,seeds in SEEDS.items() for s in seeds)
LEVELS = (0,2,4)


def paired(left, right, groups, draws=10000):
    """Both inputs are boolean arrays of shape [repeat,scene,view]."""
    require(left.shape==right.shape and left.ndim==3 and left.shape[1]==len(groups),
            'Pairing or shape mismatch')
    rescue = left & ~right
    harm = ~left & right
    net = rescue.astype(np.int8) - harm
    by_scene = net.mean((0,2))
    unique = np.unique(groups)
    weight = np.array([np.count_nonzero(groups==g) for g in unique])
    effects = np.array([by_scene[groups==g].sum() for g in unique])
    sample = np.random.default_rng(20261210).integers(len(unique),size=(draws,len(unique)))
    delta = effects[sample].sum(1)/weight[sample].sum(1)
    return {'n':int(net.size), 'rescue':int(rescue.sum()), 'harm':int(harm.sum()),
            'delta_pp':float(net.mean()*100), 'by_seed_pp':(100*net.mean((1,2))).tolist(),
            'component_count':len(unique),
            'component_bootstrap_pp':(100*np.quantile(delta,[.025,.975])).tolist(),
            'positive_zero_negative_scenes':[int((by_scene>0).sum()),int((by_scene==0).sum()),int((by_scene<0).sum())]}


def summarize(packet):
    with np.load(packet,allow_pickle=False) as z:
        pred, visible, upstream = z['pred'],z['visible'],z['upstream']
        require(z['runs'].tolist()==list(RUNS) and z['methods'].tolist()==list(METHODS)
                and z['levels'].tolist()==list(LEVELS) and np.array_equal(z['scenes'],TEST),
                'Incorrect packet order')
        require(np.array_equal(z['labels'],LABELS[TEST-1]),'Unexpected labels')
    require(pred.shape==(len(RUNS),3,len(METHODS),50,605) and np.isin(pred,range(-1,5)).all(),
            'Bad predictions')
    require(visible.shape==(50,605) and visible.dtype==bool and np.all(pred[:,:,:,~visible]==-1),
            'Missing evidence scored as visible')
    require(np.all(pred[:,0,:,visible]>=0),'Missing clean prediction')
    require(np.array_equal(pred[:,:,3],np.repeat(pred[:,:1,3],3,1)), 'Full-frame control changed')
    require(np.array_equal(pred[:,0,4],pred[:,0,8]) and np.array_equal(pred[:,0,4],pred[:,0,9]),
            'Single-stream perturbation altered the clean baseline')
    require(upstream.shape==(len(RUNS),5,605) and np.isin(upstream[:-1],range(5)).all()
            and np.all(upstream[-1]==-1),'Upstream recheck incomplete')
    graph=read(DOCS/'context_edges.json')
    groups=components(graph)[TEST-1]
    target=LABELS[TEST-1]
    correct=pred==target[None,None,None,:,None]
    results={'packet_sha256':digest(packet),'scope':'same_asset_exploratory',
             'methods':METHODS,'runs':RUNS,'levels_px':LEVELS,
             'upstream_heldout_correct':{name:int((arr==np.arange(5)[:,None]).sum())
                                         for name,arr in zip(RUNS[:-1],upstream[:-1])},
             'upstream_heldout_n':3025,'stats':{},'contrasts':{}}
    for split,ids in [('hard',HARD),('simple',SIMPLE)]:
        select=np.isin(TEST,ids)
        g=groups[select]
        rows=correct[:,:,:,select,:]
        n=25*605
        vis=int(visible[select].sum())
        totals={'n_per_repeat':n,'visible_per_repeat':vis,'repeats':{}}
        for name,run in zip(RUNS,rows):
            totals['repeats'][name]={}
            for radius,hits in zip(LEVELS,run):
                totals['repeats'][name][str(radius)]={k:int(y.sum()) for k,y in zip(METHODS,hits)}
        totals['x_three_seeds']={}
        for j,radius in enumerate(LEVELS):
            totals['x_three_seeds'][str(radius)]={}
            for i,method in enumerate(METHODS):
                values=rows[:3,j,i]
                by_class={c:float(values[:,target[select]==k].mean()*100) for k,c in enumerate(CLASSES)}
                totals['x_three_seeds'][str(radius)][method]={
                    'all_pct':float(values.mean()*100),'visible_pct':float(values.sum()/(3*vis)*100),
                    'class_pct':by_class,'per_scene_correct_sum_three_seeds':values.sum((0,2)).tolist()}
        totals['scenes']=ids.tolist()
        results['stats'][split]=totals
        contrasts={}
        for j,radius in enumerate(LEVELS):
            for a,b in [('fusion','geometry'),('fusion','crop'),('crop','geometry'),
                        ('aug_crop','crop'),('aug_fusion','fusion'),('aug_geometry','geometry'),
                        ('frame','crop')]:
                contrasts[f'x_{radius}_{a}_minus_{b}']=paired(
                    rows[:3,j,METHODS.index(a)],rows[:3,j,METHODS.index(b)],g)
        for m in ['crop','geometry','fusion','frame']:
            i=METHODS.index(m)
            contrasts[f'x_minus_matched_42_{m}']=paired(rows[:1,0,i],rows[-1:,0,i],g)
        results['contrasts'][split]=contrasts
    results['primary']=results['contrasts']['hard']['x_0_fusion_minus_geometry']
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--packet',type=Path,default=DOCS/'predictions.npz')
    p.add_argument('--out',type=Path,default=OUT/'recount.json')
    args=p.parse_args()
    report=summarize(args.packet)
    write(args.out,report)
    print(report['primary'])
