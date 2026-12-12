"""Recount classifier transfer results from decisions and known test trajectories."""
import argparse
import json
import numpy as np

from .protocol import (ROOT, DOCS, TEST, HARD, SIMPLE, GRID, LABELS, digest, require, read, write,
                       bands, components, partition, index_digest)
from .transfer_metrics import DOC, SAVE, GATES, TASKS, sweep
from .summarize import paired


def fraction(hit,mask):
    n = int(mask.sum())
    a = int((hit&mask).sum())
    return {'n':n,'hits':a,'pct':100*a/n if n else None}


def load_packet(folder):
    spec = read(folder/'fits.json')
    file = folder/'decisions.npz'
    expected = read(DOCS/'active_fits.json')
    train,_,_ = partition(read(DOCS/'context_edges.json'))
    require(digest(file)==spec['sha256'] and spec['all_control_actions_equal'] and
            digest(DOCS/'walks.npz')==expected['packet_sha256'],'Changed predictions')
    with np.load(DOCS/'walks.npz',allow_pickle=False) as z:
        require(z['runs'].tolist()[:3]==['x_42','x_43','x_44'] and np.array_equal(z['scenes'],TEST),
                'Wrong reference order')
        h,actions,p18 = z['history'][:3],z['choices'][:3],z['p'][:3]
    p50 = np.full_like(p18,np.nan)
    ops = np.full((2,2,4,3,len(TEST)*605,5),-2,np.int8)
    require(len(spec['fits'])==len(TASKS),'Missing record')
    with np.load(file,allow_pickle=False) as z:
        for seed,f in TASKS:
            key = f'x{f}_{seed}'
            record = spec['fits'][key]
            ident = record['identity']
            src = ident['source']
            require(ident['name']==key and src['training']==train.tolist() and
                    src['gates']==list(GATES) and src['reference']==expected['packet_sha256']
                    and record['max_weight_error']==0,'Wrong training identity')
            if (seed,f)==TASKS[0]:
                for filename,sha in src['code'].items():
                    require(digest(ROOT/filename)==sha,f'Changed source {filename}')
                first = src
            require(src==first, 'Mixed source versions')
            allowed,held = bands('x',f)
            mask = np.tile(held,len(TEST))
            ids = z[key+'_ids']
            require(np.array_equal(ids,((TEST[:,None]-1)*605+np.flatnonzero(held)).ravel())
                    and ident['upstream_ids']==index_digest(np.tile(allowed,5))
                    and ident['n_images']==int(allowed.sum()*5)
                    and ident['gate_views']==int(allowed.sum()*len(train))
                    and np.abs(GRID[allowed,0,None]-GRID[held,0]).min()>=20,'Bad fold rows')
            i = seed-42
            require(np.array_equal(ids,h[i,mask,0]) and np.all((h[i,mask]<0)|held[h[i,mask]%605]),
                    'Cross-band path')
            arr = z[key+'_ops']
            require(arr.shape==(2,2,4,len(ids),5) and arr.dtype==np.int8 and
                    np.array_equal(arr[0,0,0],actions[i,mask]),'Bad gate order or positive control')
            ops[:,:,:,i][:,:,:,mask,:] = arr
            p50[i,mask] = z[key+'_p50']
    visible = p18.sum(-1)>0
    require(np.all(np.isfinite(p50)) and np.all(p50>=0) and np.all(p50<=1)
            and np.array_equal(p50.sum(-1)>0,visible)
            and np.allclose(p50.sum(-1),visible.astype(float),atol=1e-5,rtol=0)
            and np.isin(ops,[-1,0,1]).all(),'Missing or invalid scores and decisions')
    return h,(p18,p50),ops


def path_scores(h,table):
    starts = ((TEST[:,None]-1)*605+np.arange(605)).ravel()
    require(np.all(h[:,:,0]==starts) and np.all((h<0)|(h//605==starts[None,:,None]//605))
            and not np.any((h[:,:,1:]>=0)&(h[:,:,:-1]<0)),'Broken path')
    local = np.searchsorted(starts,np.maximum(h,0))
    x = table[np.arange(h.shape[0])[:,None,None],local]
    q = np.where((h>=0)&(x.sum(-1)>0),x.argmax(-1),-1)
    valid = q>=0
    for j in range(1,6):
        valid[:,:,j] &= ~(h[:,:,:j]==h[:,:,j,None]).any(2)
    conflict = np.where(valid,q,5).min(2)<np.where(valid,q,-1).max(2)
    return x,q,valid,conflict


def selectors(x,q,valid,h,ops):
    """Gate, five vetoes and simple comparators. No ground truth is used."""
    gate = np.repeat(q[None,:,:,0],4,axis=0)
    rule = np.repeat(q[None,:,:,0],5,axis=0)
    latest = q[:,:,0].copy()
    for j in range(1,6):
        op = ops[:,:,:,j-1]
        novel = valid[:,:,j]
        new = q[:,:,j]
        require(np.all((op==-1)==(h[:,:,j]<0)) and not np.any((op==0)&~novel)
                and not np.any((op==1)&novel&(gate<0)),'Invalid gate override')
        gate = np.where(op==0,new,gate)
        take = novel&((rule<0)|(rule==new)|(new!=np.arange(5)[:,None,None]))
        rule = np.where(take,new,rule)
        latest = np.where(novel,new,latest)
    scores = np.where(valid[...,None],x,0)
    any_valid = valid.any(2)
    best = scores.max(3).argmax(2)
    confidence = np.take_along_axis(q,best[...,None],axis=2)[...,0]
    mean = scores.sum(2)/np.maximum(valid.sum(2)[...,None],1).astype(np.float32)
    return {**dict(zip(GATES,gate)),**{f'veto_{i}':v for i,v in enumerate(rule)},
            'latest':latest,'confidence':np.where(any_valid,confidence,-1),
            'mean':np.where(any_valid,mean.argmax(2),-1),'start':q[:,:,0]}


def interval(x):
    ok = x[np.isfinite(x)]
    return {'valid_draws':len(ok),'interval_pp':np.quantile(ok,[.025,.975]).tolist() if len(ok) else None}


def boot_rate(equal,mask,groups,draws):
    def total(v):
        by_scene = v.sum((0,2))
        return np.array([by_scene[groups==g].sum() for g in np.unique(groups)])
    hits,n = total(equal&mask),total(mask)
    den = draws@n
    return np.divide(100.*(draws@hits),den,out=np.full(len(den),np.nan),where=den>0)


def contrast(rates):
    # Order: train feature source, train correctness source.
    a,b,c,d = rates
    return {'scores':((c-a)+(d-b))/2,'targets':((b-a)+(d-c))/2,
            'targets_minus_scores':b-c,'joint':d-a}


def decomposition(a,b,c,d):
    # a,b are the two own-cohort rates, c,d are the corresponding common rates.
    return {'own_gap':b-a,'common_gap':d-c,'r50_composition':b-d,
            'r18_composition':c-a,'composition_sum':(b-d)+(c-a)}


def analyze(views,scenes):
    select = np.isin(TEST,scenes)
    y = LABELS[scenes-1][None,:,None]
    groups = components(read(DOCS/'context_edges.json'))[scenes-1]
    ng = len(np.unique(groups))
    draws = np.random.default_rng(20261212).multinomial(ng,np.full(ng,1/ng),10000)
    def subset(a):
        return a.reshape(3,len(TEST),605)[:,select]
    systems = [(subset(conf),{k:subset(v) for k,v in pred.items()}) for conf,pred in views]
    common = systems[0][0]&systems[1][0]
    check = {'n':common.size, 'common':int(common.sum())}
    result = {'check':check,'scenes':scenes.tolist(),'groups':ng}
    rates,boot = [],[]
    for tag,(conf,pred),gate in zip(('18','50'),systems,('18_18','50_50')):
        match = pred[gate]==pred['veto_1']
        correct = pred[gate]==y
        check['n'+tag] = int(conf.sum())
        check['same'+tag] = int((conf&match).sum())
        check['correct'+tag] = int(correct.sum())
        check['common_same'+tag] = int((common&match).sum())
        cohorts = {'own':conf,'common':common,'only':conf&~common,'all':np.ones_like(conf)}
        stats = {k:fraction(match,m) for k,m in cohorts.items()}
        reference = ['latest','veto_1','confidence','mean']
        stats['gate_advantage'] = {k:paired(correct,pred[k]==y,groups) for k in reference}
        stats['accuracy'] = {k:fraction(v==y,np.ones_like(conf)) for k,v in pred.items()}
        stats['accuracy_by_seed'] = {k:[float(100*(u==y[0]).mean()) for u in pred[k]]
                                     for k in [gate,*reference]}
        stats['single_veto_match_pct'] = [fraction(pred[gate]==pred[f'veto_{i}'],conf)['pct']
                                           for i in range(5)]
        stats['per_seed'] = [{k:fraction(match[i],m[i]) for k,m in cohorts.items()} for i in range(3)]
        stats['gate_cells'] = {k:fraction(pred[k]==pred['veto_1'],conf)['pct'] for k in GATES}
        z = contrast(list(stats['gate_cells'].values()))
        sims = contrast([boot_rate(pred[k]==pred['veto_1'],conf,groups,draws) for k in GATES])
        stats['training_effects'] = {k:{'pp':v,**interval(sims[k])} for k,v in z.items()}
        stats['per_scene'] = {k:{'n':m.sum((0,2)).tolist(),'same':(m&match).sum((0,2)).tolist()}
                              for k,m in cohorts.items()}
        result['r'+tag] = stats
        rates.append([stats[k]['pct'] for k in ('own','common')])
        boot.append([boot_rate(match,m,groups,draws) for m in (conf,common)])
    estimates = decomposition(*np.array(rates).T.ravel())
    samples = decomposition(boot[0][0],boot[1][0],boot[0][1],boot[1][1])
    require(abs(estimates['own_gap']-estimates['common_gap']-estimates['composition_sum'])<1e-9,
            'Cohort decomposition does not sum')
    result['gap'] = {k:{'pp':float(v),**interval(samples[k])} for k,v in estimates.items()}
    result['matched_accuracy_change'] = paired(systems[1][1]['50_50']==y,systems[0][1]['18_18']==y,groups)
    return result


def summarize(folder):
    h,scores,ops = load_packet(folder)
    both = {}
    for i,(name,path) in enumerate([('active',h),('altitude',np.stack([sweep(row[:,0]) for row in h]))]):
        output = []
        for j,p in enumerate(scores):
            x,q,valid,conf = path_scores(path,p)
            pred = selectors(x,q,valid,path,ops[i,j])
            output.append((conf,pred))
        both[name] = {split:analyze(output,s) for split,s in [('hard',HARD),('simple',SIMPLE)]}
    return both


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local',action='store_true',help='Analyze local fits instead of the published packet')
    args = parser.parse_args()
    result = summarize(SAVE if args.local else DOC)
    if not args.local:
        require(json.loads(json.dumps(result))==read(DOC/'results.json'),'Archived numbers disagree')
    write(SAVE/('results.json' if args.local else 'recount.json'),result)
    print(result['active']['hard']['check'])
    print(result['active']['hard']['gap'])
