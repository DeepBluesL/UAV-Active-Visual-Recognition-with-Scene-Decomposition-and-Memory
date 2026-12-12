"""Recount candidate selection, class asymmetry and held-out asset sensitivity."""
import argparse
from pathlib import Path

import numpy as np

from .conflict_report import Sample, selection
from .conflicts import STARTS, POLICIES, reference
from .protocol import (DOCS, HARD, SIMPLE, CLASSES, LABELS, digest,
                       require, read, write)
from .reliability import (OUT, PAPER, METHODS, REGIMES, PREVIOUS, sources, cohort,
                          precision_prior, verify_previous)
from .transfer_metrics import TASKS
from .transfer_report import path_scores, selectors


def load(folder):
    verify_previous()
    log, replay = (read(folder/f) for f in ('fits.json','replay.json'))
    require(replay['sha256']==digest(folder/'actions.npz') and replay['training']==digest(folder/'fits.json')
            and replay['script']==digest(Path(__file__).with_name('reliable_replay.py'))
            and replay['methods']==list(METHODS) and replay['policies']==list(POLICIES)
            and replay['regimes']==list(REGIMES) and replay['source_controls_equal']
            and log['source']==sources(),'Changed study identity')
    summary = {}
    for omit,mode in enumerate(REGIMES):
        scenes, bg = cohort(omit)
        require(not set(bg[scenes-1]) & set(bg[np.r_[HARD,SIMPLE]-1]), 'Background overlap')
        for f in range(3):
            Z = log['support'][f'{mode}_x{f}']
            require(Z['scenes']==scenes.tolist(), 'Wrong training population')
            for version in ('projected','crop'):
                parts = sum(Z[version]['groups'],[])
                require(sorted(parts)==np.unique(bg[scenes-1]).tolist()
                        and Z[version]['classes']==list(range(omit,5)), 'Calibration overlap')
            if not omit:
                record, = [r for r in read(DOCS/'split.json')['folds'] if r['mode']=='x' and r['fold']==f]
                require(Z['row_digest']==record['fit_ids_sha256'] and Z['n']==record['training_scene_frames'],
                        'Training eligibility mismatch')
        for arch in ('18','50'):
            matrices = []
            for seed,f in TASKS:
                r = log['fits'][f'x{f}_{seed}'][mode+'_'+arch]
                counts = np.array(r['confusion'])
                require(counts.sum()==log['support'][f'{mode}_x{f}']['n']
                        and np.allclose(precision_prior(counts),r['prior'])
                        and (not omit or counts[0].sum()==0), 'Training precision mismatch')
                matrices.append(counts)
            merged = sum(matrices)
            summary[mode+'_'+arch] = {'counts':merged.tolist(),
                                     'pooled_precision':(100*merged.diagonal()/merged.sum(0)).tolist()}
    with np.load(folder/'actions.npz',allow_pickle=False) as packet:
        ops, support = packet['ops'],packet['support']
    require(ops.shape==(2,3,2,len(METHODS),3,3,len(STARTS),5) and ops.dtype==np.int8
            and support.shape==(2,len(STARTS),10) and np.isfinite(support).all(), 'Bad packet layout')
    with np.load(PREVIOUS/'cross.npz') as baseline:
        cross = baseline['ops']
        for j in range(2):
            require(np.array_equal(ops[0,:,j,:2], cross[:,j,1-j][:,[0,2]]), 'Base choices differ')
    extra = read(folder/'cached.json')
    require(extra['sha256']==digest(folder/'cached.npz') and extra['main']==digest(folder/'fits.json')
            and extra['plan']==digest(PAPER/'CACHED.md')
            and extra['methods']==['visual_only','direct_visual','paired']
            and extra['code']==digest(Path(__file__).with_name('reliable_cached.py')), 'Invalid follow-up')
    for key, item in log['support'].items():
        require(extra['support'][key]['groups']==item['crop']['groups'], 'Calibration groups differ')
    with np.load(folder/'cached.npz', allow_pickle=False) as packet:
        more, raw = packet['ops'],packet['support']
    require(more.shape==(2,3,2,3,3,3,len(STARTS),5) and more.dtype==np.int8 and
            raw.shape==(2,len(STARTS),5) and np.isfinite(raw).all(), 'Invalid cached packet')
    return ops,support,summary,more,raw


def accuracy(values, mask):
    return (100*values[...,mask].mean(-1)).tolist()


def comparison(values, reference, sample, mask=None):
    """Average source correctness per target, keeping the full 3x3 grid."""
    delta = values.astype(np.int8)-reference.astype(np.int8)
    out = sample.estimate(delta.mean(0), mask)
    if mask is None:
        pair = np.array(accuracy(delta,sample.mask[0]))
        out.update({'grid':pair.tolist(),'positive_pairs':int((pair>0).sum()),
                    'stable':bool(min(out['by_seed'])>0 and out['ci'][0]>0)})
    return out


def counts(a,b,mask,y):
    """Transition matrices of final decisions, class 5 is Unknown."""
    i = np.where(a>=0,a,5)
    j = np.where(b>=0,b,5)
    table = np.bincount((6*i[...,mask]+j[...,mask]).ravel(),minlength=36).reshape(6,6)
    rescued, harmed = table[:,y].sum()-table[y,y],table[y].sum()-table[y,y]
    return {'rescued':int(rescued),'harmed':int(harmed),'net':int(rescued-harmed),
            'transition':table.tolist()}


def diagnose(pred, event, q, scenes):
    truth = LABELS[STARTS//605]
    scene = STARTS//605+1
    direct, ranked = pred['direct'],pred['sorted']
    possible = (q==truth[None,:,None]).any(-1)
    sample = Sample(scenes)
    report = {}
    for i, label in enumerate(CLASSES):
        ids = scenes[LABELS[scenes-1]==i]
        mask = np.isin(scene,ids)
        recoverable = (direct!=i)&possible
        gains = counts(direct,ranked,mask,i)
        gains['possible'] = int(3*possible[:,mask].sum())
        gains['recoverable'] = int(recoverable[...,mask].sum())
        gains['errors'] = int((direct[...,mask]!=i).sum())
        gains['per_scene_net'] = {str(s):counts(direct,ranked,scene==s,i)['net'] for s in ids}
        gains['by_source_net'] = ((ranked[...,mask]==i).sum((1,2))-(direct[...,mask]==i).sum((1,2))).tolist()
        gains['by_method'] = {k:float(100*(a[...,mask]==i).mean()) for k,a in pred.items()}
        gains['vs_direct'] = {k:comparison(pred[k]==i,direct==i,sample,mask)
                              for k in ('sorted','swap_hp','swap_ss','paired')}
        gains['rescue_by_frame_pair'] = {}
        for key,flag in [('hp',((event['old']==0)&(event['new']==1)) |
                             ((event['old']==1)&(event['new']==0))),('all',event['conf'])]:
            take = flag & mask
            gains['rescue_by_frame_pair'][key] = {
                'rescued':int(((direct!=i)&(ranked==i)&take).sum()),
                'harmed':int(((direct==i)&(ranked!=i)&take).sum())}
        gains['by_first_pair'] = {}
        for old,new in [(0,1),(1,0)]:
            take = mask & (event['old']==old) & (event['new']==new)
            rate = {}
            for k in ('direct','sorted','swap_hp','swap_ss','paired'):
                op = event['keep'].reshape(len(METHODS),3,3,-1)[METHODS.index(k)]
                rate[k] = int((np.where(op,old,new)[:,take]==0).sum())
            gains['by_first_pair'][f'{old}_{new}']={'n':int(3*take.sum()),'choose_hatch':rate}
        report[label] = gains
    return report


def free_verifier(h, scores, visible, omit):
    """Unrestricted auxiliary prediction from the same frames, not a gate."""
    rows = np.searchsorted(STARTS,np.maximum(h,0))
    seen = (h>=0)&visible[rows]
    for i in range(1,6):
        seen[...,i] &= ~(h[...,:i]==h[...,i,None]).any(-1)
    logits = np.where(seen[...,None],scores[rows],0).sum(2)
    return np.where(seen.any(-1),logits[...,omit:].argmax(-1)+omit,-1)


def metrics(pred, truth, sample, no_pred_hatch):
    correct = {k:v==truth for k,v in pred.items()}
    output = {}
    for name, val in correct.items():
        row = {'accuracy':float(100*val[...,sample.mask[0]].mean()),
               'vs_sorted':comparison(val,correct['sorted'],sample)}
        if name in ('paired','cached_paired'):
            for key in ('direct','precision','visual_only','direct_visual','own_frame','projected',
                        'confidence','mean','free_crop','cached_visual_only','cached_direct_visual',
                        'free_cached','oracle'):
                row['vs_'+key] = comparison(val,correct[key],sample)
            row['no_pred_hatch_vs_sorted'] = comparison(val,correct['sorted'],sample,no_pred_hatch)
            row['no_pred_hatch_vs_direct'] = comparison(val,correct['direct'],sample,no_pred_hatch)
            row['by_class'] = {}
            row['vs_sorted_counts'] = {
                'rescued':int((val & ~correct['sorted'])[:,sample.mask].sum()),
                'harmed':int((~val & correct['sorted'])[:,sample.mask].sum())}
            for i, label in enumerate(CLASSES):
                if (sample.mask[0] & (truth==i)).any():
                    row['by_class'][label] = comparison(val,correct['sorted'],sample,truth==i)
            row['drop_one_more'] = {label:comparison(val,correct['sorted'],sample,truth!=i)
                                    for i,label in enumerate(CLASSES) if (sample.mask[0] & (truth==i)).any()}
        output[name] = row
    # Compare the two gate increments within each start before resampling groups.
    cached_gain = correct['cached_paired'].astype(np.int8) - correct['cached_visual_only']
    crop_gain = correct['paired'].astype(np.int8) - correct['visual_only']
    output['cached_paired']['gate_effect_difference_vs_crop'] = comparison(
        cached_gain, crop_gain, sample)
    return output


def demand(q, valid, acts, omit):
    """Count unique crops required by a lazy implementation of paired verification."""
    shape = acts.shape[:-1]
    used = np.zeros((*shape,6),bool)
    held = np.zeros(shape,int)
    for i in range(1,6):
        label = np.take_along_axis(q[None],held[...,None],axis=-1)[...,0]
        new = q[...,i]
        ask = valid[...,i] & (label>=omit) & (new>=omit) & (label!=new)
        used[...,i] = ask
        for step in range(i):
            used[...,step] |= ask & (held==step)
        held = np.where(acts[...,i-1]==0,i,held)
    return used.sum(-1)


def summarize(folder):
    ops, aux, train, more, raw = load(folder)
    histories,scores,_ = reference()
    truth = LABELS[STARTS//605]
    report = {'training':train,'diagnosis':{}}
    samples = {}
    for tag, scenes in [('hard',HARD),('simple',SIMPLE)]:
        samples[tag] = Sample(scenes)
        samples[tag+'_no_hatch'] = Sample(scenes[LABELS[scenes-1]!=0])
    for k,h in enumerate(histories):
        for j,table in enumerate(scores):
            direction = '18to50' if j else '50to18'
            x,q,valid,_ = path_scores(h,table)
            no_hatch = ~(q==0).any(-1)
            visible = table.sum(-1)>0
            require(np.all(visible==visible[0]), 'Visibility depends on seed')
            base = selectors(x,q,valid,h,ops[0,k,j,:4,0])
            for omit,mode in enumerate(REGIMES):
                decision = ops[omit,k,j].reshape(-1,3,len(STARTS),5)
                z = selection(h,table,decision)
                pred = dict(zip(METHODS,z['final'].reshape(len(METHODS),3,3,len(STARTS))))
                if not omit and k==0 and j==1:
                    for tag,scenes in [('hard',HARD),('simple',SIMPLE)]:
                        report['diagnosis'][tag] = diagnose(pred,z,q,scenes)
                for name in ('confidence','latest','mean','veto_1'):
                    pred[name] = np.broadcast_to(base[name],(3,3,len(STARTS)))
                free = free_verifier(h,aux[omit,:,:5],visible[0],omit)
                pred['free_crop'] = np.broadcast_to(free,(3,3,len(STARTS)))
                free = free_verifier(h,raw[omit],visible[0],omit)
                pred['free_cached'] = np.broadcast_to(free,(3,3,len(STARTS)))
                possible = np.where((q==truth[None,:,None]).any(-1),truth,-1)
                pred['oracle'] = np.broadcast_to(possible,(3,3,len(STARTS)))
                extra = selection(h,table,more[omit,k,j].reshape(-1,3,len(STARTS),5))
                pred.update(zip(('cached_visual_only','cached_direct_visual','cached_paired'),
                                extra['final'].reshape(3,3,3,len(STARTS))))
                cost = demand(q,valid,ops[omit,k,j,METHODS.index('paired')],omit)
                out = report.setdefault(mode,{}).setdefault(POLICIES[k],{}).setdefault(direction,{})
                for name,sample in samples.items():
                    if not omit or name.endswith('_no_hatch'):
                        out[name] = metrics(pred,truth,sample,no_hatch)
                        out[name]['paired']['demand'] = {
                            'requested':int(cost[:,sample.mask].sum()),
                            'available':int(3*valid[sample.mask].sum()),
                            'triggered':int((cost[:,sample.mask]>0).sum())}
    require(report['diagnosis']['hard']['Hatchback']['net']==2003, 'Historical count changed')
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local',action='store_true')
    args = parser.parse_args()
    report = summarize(OUT if args.local else PAPER)
    if not args.local:
        require(report==read(PAPER/'results.json'),'Recount differs')
    write(OUT/('results.json' if args.local else 'recount.json'),report)
    print(report['all_train']['active18']['18to50']['hard_no_hatch']['paired']['vs_sorted'])
