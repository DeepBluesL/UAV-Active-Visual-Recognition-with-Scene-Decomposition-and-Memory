"""Check the controller crossover with paired resampling of the same scenes."""
import argparse
import numpy as np

from .protocol import DOCS, TEST, HARD, SIMPLE, LABELS, GRID, read, write, require, digest, components
from .transfer_metrics import DOC, SAVE, TASKS, sweep
from .transfer_report import load_packet, path_scores, selectors, boot_rate, interval, fraction, decomposition
from .verify_walk import verify


def paths(folder,reference,p50):
    log = read(folder/'paths.json')
    require(digest(folder/'paths.npz')==log['sha256'] and log['plan']==digest(DOC/'PATH_CHECK.md')
            and digest(DOC.parents[1]/'strict_views/transfer_paths.py')==log['code']
            and log['source']==digest(folder/'decisions.npz'),'Follow-up mismatch')
    h = np.full_like(reference,-1)
    ops = np.full((2,*reference.shape[:2],5),-2,np.int8)
    dist = np.zeros(reference.shape[:2],np.uint8)
    direct = np.zeros((*dist.shape,4),np.int8)
    with np.load(folder/'paths.npz') as z:
        for seed,f in TASKS:
            key = f'x{f}_{seed}'
            row = z[key+'_h']
            i = seed-42
            mask = np.isin(reference[i,:,0],row[:,0])
            require(np.array_equal(reference[i,mask,0],row[:,0]) and
                    log['folds'][key]['control_max_error']==0,'Movement control not paired')
            h[i,mask] = row
            ops[:,i][:,mask] = z[key+'_ops']
            dist[i,mask] = z[key+'_distance']
            direct[i,mask] = z[key+'_direct']
    for i in range(3):
        pred,_ = verify(h[i],ops[1,i],dist[i],p50[i],'x',TEST)
        require(np.array_equal(direct[i],pred[:,[1,4,5,6]]),'Incorrect active prediction')
    return h,ops


def distance(h):
    delta = np.abs(np.diff(GRID[h%605],axis=2)).sum(-1)
    return np.where(h[:,:,1:]>=0,delta,0).sum(2)


def equal_prefix(conditions):
    """Truncate all trajectories to the fewest moves at each paired start."""
    length = np.minimum.reduce([(h>=0).sum(-1) for _,h,_ in conditions])
    keep = np.arange(6)<length[...,None]
    return [(name,np.where(keep,h,-1),np.where(keep[...,1:],ops,-1)) for name,h,ops in conditions]


def analyze_paths(conditions,scores):
    summaries = {}
    for policy,h,operations in conditions:
        dist = distance(h)
        require(dist.max()<=40,'Budget exceeded')
        systems = []
        for j,p in enumerate(scores):
            x,q,valid,conf = path_scores(h,p)
            ops = operations[j]
            if ops.ndim==3:
                ops = np.broadcast_to(ops,(4,*ops.shape))
            result = selectors(x,q,valid,h,ops)
            gate = result['50_50' if j else '18_18']
            systems.append((conf,gate==result['veto_1'],gate,result['latest'],result['veto_1']))
        summaries[policy] = (dist,(h>=0).sum(-1)-1,systems)

    report = {}
    for split,scenes in [('hard',HARD),('simple',SIMPLE)]:
        groups = components(read(DOCS/'context_edges.json'))[scenes-1]
        ng = len(np.unique(groups))
        draws = np.random.default_rng(20261212).multinomial(ng,np.full(ng,1/ng),10000)
        def select(x):
            return x.reshape(3,len(TEST),605)[:,np.isin(TEST,scenes)]
        y = LABELS[scenes-1][None,:,None]
        tab = {}
        estimates = {}
        for policy,(dist,moves,systems) in summaries.items():
            entry = {'mean_distance':float(select(dist).mean()),'mean_moves':float(select(moves).mean()),
                     'moved':int((select(moves)>0).sum())}
            common = select(systems[0][0]&systems[1][0])
            pct,sim,per_seed = [],[],[]
            for name,values in zip(('r18','r50'),systems):
                conf,match,gate,latest,rule = map(select,values)
                masks = (conf,common)
                stats = [fraction(match,m) for m in masks]
                by_seed = [[fraction(match[i],m[i])['pct'] for i in range(3)] for m in masks]
                entry[name] = {'accuracy':float(100*(gate==y).mean()),'latest':float(100*(latest==y).mean()),
                               'rule':float(100*(rule==y).mean()),'own':stats[0],'common':stats[1],
                               'per_seed_own_common':by_seed}
                pct.extend(v['pct'] for v in stats)
                sim.extend(boot_rate(match,m,groups,draws) for m in masks)
                per_seed.extend(np.array(by_seed))
            def gap(arr):
                return decomposition(arr[0],arr[2],arr[1],arr[3])
            point,draw,seed = map(gap,(pct,sim,per_seed))
            estimates[policy] = (point,draw)
            entry['gaps'] = {k:{'pp':v,'seeds':seed[k].tolist(),**interval(draw[k])} for k,v in point.items()}
            tab[policy] = entry
        for left,right in [('controller18','controller50'),('controller18','altitude'),('controller50','altitude')]:
            a,b = estimates[left],estimates[right]
            tab[left+'_minus_'+right] = {k:{'pp':a[0][k]-b[0][k],**interval(a[1][k]-b[1][k])}
                                         for k in a[0]}
        report[split] = tab
    return report


def compare(folder):
    active,scores,original = load_packet(folder)
    other,extra = paths(folder,active,scores[1])
    altitude = np.stack([sweep(row[:,0]) for row in active])
    conditions = [('controller18',active,original[0]),('controller50',other,extra),
                  ('altitude',altitude,original[1])]
    report = analyze_paths(conditions,scores)
    report['equal_moves'] = analyze_paths(equal_prefix(conditions),scores)
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local',action='store_true')
    args = parser.parse_args()
    result = compare(SAVE if args.local else DOC)
    if not args.local:
        require(result==read(DOC/'path_results.json'),'Acquisition recount mismatch')
    write(SAVE/('path_results.json' if args.local else 'path_recount.json'),result)
    print(result['hard']['controller18_minus_controller50']['composition_sum'])
