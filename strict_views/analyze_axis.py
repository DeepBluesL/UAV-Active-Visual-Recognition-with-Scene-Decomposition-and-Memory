"""Paired scene-level audit of directional changes in local veto utility."""
import argparse
import json
from zipfile import ZipFile

import numpy as np
from .analyze_shift import DOC, BASE, pieces, replay
from .protocol import DOCS, LABELS, HARD, SIMPLE, TEST, GRID, read, write, require, digest, components
from .verify_walk import verify


def rows(folder):
    meta = read(folder/'axis.json')
    require(meta['packet']==digest(folder/'axis.npz') and meta['y42_reproduced']
            and meta['plan']==digest(DOC/'AXIS.md'),'Directional replication changed')
    require(digest(DOCS/'walks.npz')==read(DOCS/'active_fits.json')['packet_sha256'],
            'Strict trajectories changed')
    starts = ((TEST[:,None]-1)*605+np.arange(605)).ravel()
    truth = LABELS[starts//605]
    with np.load(DOCS/'walks.npz') as strict, np.load(folder/'axis.npz') as extra, \
            ZipFile(folder/'cases.zip') as archive:
        legacy = json.loads(archive.read('manifest.json'))
        for seed in [42,43,44]:
            old = [v for _,v in pieces(archive,legacy,'x_'+str(seed))]
            order = np.concatenate([v['h'][0,:,0] for v in old]).argsort()
            h,q,op = (np.concatenate([v[k][index] for v in old])[order] for k,index in
                      [('h',0),('top1',(0,0)),('ops',0)])
            require(np.array_equal(h[:,0],starts),'Legacy ordering error')
            yield 'legacy',seed,q[:,0],replay(q,op,h,truth)[0]
            for axis in ('x','y'):
                if axis=='x' or seed==42:
                    i = strict['runs'].tolist().index(f'{axis}_{seed}')
                    h,p,op = (strict[k][i] for k in ['history','p','choices'])
                else:
                    def concat(k):
                        return np.concatenate([extra[f'y{f}_{seed}_{k}'] for f in range(3)])
                    order = concat('history')[:,0].argsort()
                    h,p,op,d,direct = [concat(k)[order] for k in
                                        ('history','p','choices','distance','direct')]
                    pred,_ = verify(h,op,d,p,'y',TEST)
                    require(np.array_equal(pred[:,[1,4,5,6]],direct),'New Y readout mismatch')
                require(np.array_equal(h[:,0],starts),'Strict ordering error')
                single = np.where(p.sum(1)>0,p.argmax(1),-1)
                q = np.where(h>=0,single[np.searchsorted(starts,h)],-1)
                yield axis,seed,single,replay(q,op,h,truth)[0]


def event(data,truth):
    mask = data['first']==1
    return np.stack([mask,mask&(data['previous']==truth),mask&(truth==1),
                     mask&(np.where(data['keep'],data['previous'],1)==truth)],axis=-1)


def draw_utility(table,groups,draws):
    # table axes: seed, scene, [eligible, old correct, new correct, optional gate correct]
    sums = table.sum(0)
    n = sums.sum(0)
    by_group = np.stack([sums[groups==g].sum(0) for g in np.unique(groups)])
    sampled = draws@by_group
    denom = sampled[:,0]
    ci = np.divide(100.*(sampled[:,2]-sampled[:,1]),denom,
                   out=np.full(len(denom),np.nan),where=denom>0)
    return {'counts':n.tolist(),'by_seed':table.sum(1).tolist(),
            'accept_minus_keep_pp':float(100*(n[2]-n[1])/n[0]) if n[0] else None,
            'interval':np.nanquantile(ci,[.025,.975]).tolist() if n[0] else None,
            'nonempty_draws':int((denom>0).sum())},ci


def pair_table(q,truth):
    # Axis-invariant one-move set. Each of the four other heights occurs once.
    source = np.repeat(np.arange(605),4)
    dest = np.concatenate([np.delete(np.arange(5),v%5)+5*(v//5) for v in range(605)])
    require(np.array_equal(GRID[source,:2],GRID[dest,:2]) and np.all(source!=dest),'Bad altitude pair')
    before,after = q[...,source],q[...,dest]
    mask = (before>=0)&(before!=1)&(after==1)
    return np.stack([mask,mask&(before==truth),mask&(after==truth)],axis=-1)


def analyze(folder):
    runs = {k:[] for k in ['legacy','x','y']}
    for name,seed,single,values in rows(folder):
        require(seed==42+len(runs[name]),'Wrong repeat order')
        runs[name].append(dict(values,single=single))
    report = {}
    for split,scenes in [('hard',HARD),('simple',SIMPLE)]:
        groups = components(read(DOCS/'context_edges.json'))[scenes-1]
        ng = len(np.unique(groups))
        draws = np.random.default_rng(20261210).multinomial(ng,np.full(ng,1/ng),10000)
        keep = np.isin(TEST,scenes)
        truth = LABELS[scenes-1][None,:,None]
        tab = {'paths':{},'altitude':{},'common_altitude':{},'endpoints':{}}
        pairs = {}
        for name,batches in runs.items():
            data = {k:np.stack([v[k] for v in batches]).reshape(3,50,605)[:,keep] for k in batches[0]}
            pairs[name] = pair_table(data['single'],truth)
            tab['paths'][name] = event(data,truth).sum(2)
            tab['altitude'][name] = pairs[name].sum(2)
            metrics = {}
            for k in ['gate','rule','latest']:
                metrics[k+'_pct'] = float(100*(data[k]==truth).mean())
            metrics['conflicts'] = int(data['conflict'].sum())
            metrics['matched'] = int((data['conflict']&data['equal']).sum())
            metrics['agreement_pct'] = 100*metrics['matched']/metrics['conflicts']
            metrics['per_seed_agreement_pct'] = [100*float(e[c].mean()) for c,e in
                                                 zip(data['conflict'],data['equal'])]
            tab['endpoints'][name] = metrics
        common = pairs['x'][...,0]&pairs['y'][...,0]
        for axis in ('x','y'):
            tab['common_altitude'][axis] = (pairs[axis]&common[...,None]).sum(2)
        for section in ('paths','altitude','common_altitude'):
            table = tab[section]
            simulated = {}
            for name,matrix in table.items():
                table[name],simulated[name] = draw_utility(matrix,groups,draws)
            diff = simulated['x']-simulated['y']
            table['x_minus_y_interval'] = np.nanquantile(diff,[.025,.975]).tolist()
            table['x_minus_y_pp'] = table['x']['accept_minus_keep_pp']-table['y']['accept_minus_keep_pp']
        report[split] = tab
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local',action='store_true')
    args = parser.parse_args()
    result = analyze(BASE if args.local else DOC)
    if not args.local:
        require(result==read(DOC/'axis_results.json'),'Directional recount mismatch')
    write(BASE/('axis_results.json' if args.local else 'axis_recount.json'),result)
    print(result['hard']['paths'])
