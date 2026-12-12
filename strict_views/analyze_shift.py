"""Recount the archived crossover and paired selector tests using NumPy only."""
import argparse
import hashlib
from io import BytesIO
import itertools
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

import numpy as np

from .protocol import (DOCS,ROOT,TEST,HARD,SIMPLE,LABELS,read,write,require,digest,bands,components)
from .summarize import paired

BASE = ROOT/'output/gate_shift'
DOC = ROOT/'docs/gate_shift'
CELLS = [f'{k:03b}' for k in range(8)]
REPEATS = ['x_42','x_43','x_44','y_42']
CONTROL = ['reproduction','preprocess','scenes82','buffered','strict_sorted','inside',
           'outside','inside_sorted','outside_sorted','matched']


def pack():
    meta = read(BASE/'manifest.json')
    require(meta['script']==digest(Path(__file__).with_name('crossover.py')) and
            meta['plan']==digest(DOC/'PLAN.md') and len(meta['fits'])==12,'Stale run')
    with ZipFile(BASE/'cases.zip','w',compression=ZIP_STORED) as archive:
        for key,entry in meta['fits'].items():
            file = BASE/f'cases/{key}.npz'
            require(digest(file)==entry['packet'] and digest(file.with_suffix('.pt'))==entry['weights']
                    and max(entry['max_weight_error'])<1e-6,'Unverified gate')
            archive.write(file,file.name)
        for name in ['endpoint_audit.json','manifest.json']:
            archive.write(BASE/name,name)


def replay(q,op,h,y,veto=1):
    """Use top-1 labels only. Enforce all original validity/novelty overrides."""
    n = len(q)
    gate, rule, latest = [q[:,0].copy() for _ in range(3)]
    conflict = np.zeros(n,bool)
    first = np.full(n,-1,np.int8)
    first_previous = first.copy()
    first_keep = np.zeros(n,bool)
    decisions = np.zeros((5,5,2),np.int64)
    for t in range(1,6):
        a = op[:,t-1]
        incoming = q[:,t]
        used = h[:,t]>=0
        repeat = (h[:,:t]==h[:,t,None]).any(1)
        novel = used & ~repeat & (incoming>=0)
        require(np.all(a[~used]==-1) and np.isin(a[used],[0,1]).all() and
                np.all(a[used&~novel]==1) and np.all(a[novel&(gate<0)]==0),
                'Invalid replacement, padding or initialization')
        different = novel & (gate>=0) & (gate!=incoming)
        k = different & ~conflict
        first[k], first_previous[k], first_keep[k] = incoming[k],gate[k],a[k]==1
        conflict |= different
        np.add.at(decisions,(gate[different],incoming[different],a[different]),1)
        gate = np.where(a==0,incoming,gate)
        latest = np.where(novel,incoming,latest)
        rule = np.where(novel&((rule<0)|(rule==veto)|(incoming!=veto)),incoming,rule)
    require(np.all(conflict | (rule==gate)),'Disagreement on non-conflicting episode')
    return dict(gate=gate, rule=rule, latest=latest, first=first, previous=first_previous,
                keep=first_keep, conflict=conflict, good=gate==y, equal=rule==gate,
                oracle=(q==y[:,None]).any(1)),decisions


def pieces(archive,meta,name):
    axis, seed = name.split('_')
    for fold in range(3):
        key = f'{axis}{fold}_{seed}'
        payload = archive.read(key+'.npz')
        require(hashlib.sha256(payload).hexdigest()==meta['fits'][key]['packet'],'Changed decisions')
        with np.load(BytesIO(payload),allow_pickle=False) as data:
            z = {k:data[k] for k in data.files}
        h = z['h']
        expected = (605*(TEST[:,None]-1)+np.flatnonzero(bands(axis,fold)[1])).ravel()
        require(np.array_equal(h[0,:,0],expected) and np.array_equal(h[1,:,0],expected)
                and np.all((h<0)|(h//605==expected[None,:,None]//605))
                and np.all((h[1]<0)|bands(axis,fold)[1][h[1]%605]),'Path alignment changed')
        require(z['cells'].tolist()==CELLS and z['controls'].tolist()==
                (CONTROL if name=='x_42' else CONTROL[:-1]),'Decision order changed')
        require(np.array_equal(z['alt'][0],z['ops'][3]),'Failed refit')
        require(np.isin(z['top1'],np.arange(-1,5)).all() and
                np.all((z['top1']==-1)|(h[None]>=0)),'Invalid top-1')
        counts = {k:z[k] for k in ('strict','buffered','inside','outside','matched') if k in z}
        require(np.array_equal(counts['inside'].sum(1),counts['outside'].sum(1)), 'Unpaired proxies')
        z['counts'] = counts
        yield key,z


def rate(a,b):
    return 100*int(a)/int(b) if b else None


def decision_table(records):
    q, prev, keep = (records[k] for k in ('first','previous','keep'))
    conflict = q>=0
    result = {}
    for name,mask in [('incoming_pickup',q==1),('leaving_pickup',conflict&(prev==1)),
                      ('neither',conflict&(q!=1)&(prev!=1)),('all',conflict)]:
        result[name] = {'n':int(mask.sum()),'retain':int(keep[mask].sum()),
                        'match':int(((keep==(q==1))&mask).sum())}
    return result


def stats(r,y):
    conf,eq = r['conflict'],r['equal']
    good,rule = r['good'], r['rule']==y
    return {'n':int(eq.size),'conflicts':int(conf.sum()),'matched':int(eq[conf].sum()),
            'agreement_pct':rate(eq[conf].sum(),conf.sum()),'all_agreement_pct':float(eq.mean()*100),
            'gate_pct':float(good.mean()*100),'rule_pct':float(rule.mean()*100),
            'latest_pct':float((r['latest']==y).mean()*100),'selection_ceiling_pct':float(r['oracle'].mean()*100),
            'only_gate_right':int((good&~rule).sum()),'only_rule_right':int((rule&~good).sum()),
            'both_wrong_disagree':int((~eq&~good&~rule).sum()),'first':decision_table(r)}


def contributions(values):
    # Last axis is ordered by bits for gate, classifier and path.
    out = np.zeros(values.shape[:-1]+(3,))
    for order in itertools.permutations(range(3)):
        start = 0
        for f in order:
            end = start | (4>>f)
            out[...,f] += (values[...,end]-values[...,start])/6
            start = end
    return out


def attribution(rows,groups,keep):
    # Keep all paired seeds and all 605 starts within each scene component.
    unique = np.unique(groups)
    pool = np.stack([groups==g for g in unique]).astype(np.int64)
    hits,den = [],[]
    for name in CELLS:
        r = rows[name]
        valid = r['conflict'] & keep
        hits.append(pool@(valid&r['equal']).sum((0,2)))
        den.append(pool@valid.sum((0,2)))
    hits,den = np.stack(hits,1),np.stack(den,1)
    require((den.sum(0)>0).all(),'Empty comparison')
    rates = hits.sum(0)/den.sum(0)*100
    part = contributions(rates)
    require(abs(part.sum()-(rates[-1]-rates[0]))<1e-8,'Non-additive attribution')
    rng = np.random.default_rng(20261210)
    draw = rng.multinomial(len(unique),np.ones(len(unique))/len(unique),size=10000)
    draw = draw[((draw@den)>0).all(1)]
    sample = (draw@hits)/(draw@den)*100
    ci = np.quantile(contributions(sample),[.025,.975],axis=0).T
    delta = sample[:,-1]-sample[:,0]
    keys = ['gate','classifier','path']
    return {'cells_pct':rates.tolist(),'counts':den.sum(0).tolist(),
            'change_pp':float(part.sum()),'change_interval':np.quantile(delta,[.025,.975]).tolist(),
            'draws':len(draw),'effects':{k:{'pp':float(part[j]),'interval':ci[j].tolist(),
              'four_margins_pp':[float(rates[i+(4>>j)]-rates[i]) for i in range(8) if not i&(4>>j)]}
              for j,k in enumerate(keys)}}


def join(archive,meta,repeat,scenes,reference):
    rows, ds, fits = {},{},{}
    starts,inside = [],[]
    for key,z in pieces(archive,meta,repeat):
        mask = np.isin(z['h'][0,:,0]//605+1,scenes)
        h = z['h'][:,mask]
        ids = h[0,:,0]
        starts.append(ids)
        y = LABELS[ids//605]
        held = bands(key[0],int(key[1]))[1]
        inside.append(((h[0]<0)|held[h[0]%605]).all(1))
        counts = z['counts']
        cm = counts['strict']
        require((cm.sum(0)>0).all(),'Undefined training precision')
        veto = int(np.argmin(cm.diagonal()/cm.sum(0)))
        fits[key] = {'train_veto':veto,'train_confusion':{k:v.tolist() for k,v in counts.items()}}
        for code in CELLS+z['controls'].tolist()+['train_veto']:
            if code in CELLS:
                c,t = int(code[1]),int(code[2])
                acts = z['ops'][int(code,2),mask]
            else:
                c=t=1
                acts = z['ops'][7,mask] if code=='train_veto' else z['alt'][CONTROL.index(code),mask]
            row,d = replay(z['top1'][c,t,mask],acts,h[t],y,veto if code=='train_veto' else 1)
            rows.setdefault(code,[]).append(row)
            ds[code] = ds.get(code,0)+d
    ids = np.concatenate(starts)
    order = ids.argsort()
    require(np.array_equal(ids[order],(605*(scenes[:,None]-1)+np.arange(605)).ravel()),
            'Missing or duplicate episode')
    def merge(arrays):
        return np.concatenate(arrays)[order].reshape(1,len(scenes),605)
    full = {name:{k:merge([r[k] for r in items]) for k in items[0]} for name,items in rows.items()}
    for code,key in [('000','old_'+repeat[-2:]),('111',repeat)]:
        ref = reference[key]
        r = full[code]
        require((int(r['conflict'].sum()),int((r['conflict']&r['equal']).sum()),int(r['good'].sum()))
                ==(ref['conflicts'],ref['same_on_conflicts'],ref['gate_correct']),'Endpoint disagreement')
    return full,merge(inside),ds,fits


def summary(path):
    report = {'archive_sha256':digest(path),'order':CELLS,'scope':'exploratory_same_asset',
              'training':{},'splits':{}}
    graph = components(read(DOCS/'context_edges.json'))
    with ZipFile(path) as archive:
        endpoints = json.loads(archive.read('endpoint_audit.json'))
        meta = json.loads(archive.read('manifest.json'))
        require(digest(DOC/'PLAN.md')==meta['plan'] and digest(DOCS/'active_fits.json')==meta['strict'],
                'Protocol or endpoint mismatch')
        report['endpoints'] = endpoints
        for split,scenes in [('hard',HARD),('simple',SIMPLE)]:
            groups = graph[scenes-1]
            truth = LABELS[scenes-1][None,:,None]
            runs, region,decisions = [],[],[]
            for repeat in REPEATS:
                rows,band,ds,fit = join(archive,meta,repeat,scenes,endpoints[split])
                runs.append(rows)
                region.append(band)
                decisions.append(ds)
                report['training'].update(fit)
            results = {}
            for name,ix in [('x_pooled',[0,1,2]),*[(r,[i]) for i,r in enumerate(REPEATS)]]:
                rows = {method:{key:np.concatenate([runs[i][method][key] for i in ix])
                                for key in runs[ix[0]][method]}
                        for method in runs[ix[0]] if all(method in runs[i] for i in ix)}
                inside = np.concatenate([region[i] for i in ix])
                common = np.logical_and.reduce([rows[k]['conflict'] for k in CELLS[:4]])
                info = {'metrics':{k:stats(r,truth) for k,r in rows.items()},
                        'common_conflicts':int(common.sum()),'contained_starts':int(inside.sum()),
                        'attribution':attribution(rows,groups,True),
                        'common':attribution(rows,groups,common),
                        'contained':attribution(rows,groups,inside)}
                info['paired'] = {}
                for a,b in [('outside','inside'),('outside','111'),('inside','111'),
                            ('strict_sorted','111'),('outside_sorted','outside'),
                            ('outside_sorted','inside_sorted'),('outside_sorted','111'),
                            ('111','011'),('111','rule'),('111','latest'),('outside','latest')]:
                    right = rows[b]['good'] if b in rows else rows['111'][b]==truth
                    info['paired'][a+'_minus_'+b] = paired(rows[a]['good'],right,groups)
                if name in ('x_pooled','y_42'):
                    info['transitions'] = {k:sum(decisions[i][k] for i in ix).tolist() for k in rows}
                    info['attribution_by_scene'] = {k:[[int(v) for v in a] for a in
                          (rows[k]['conflict'].sum((0,2)),(rows[k]['conflict']&rows[k]['equal']).sum((0,2)))]
                          for k in CELLS}
                results[name] = info
            report['splits'][split] = results
    return report


if __name__=='__main__':
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--pack',action='store_true')
    args = arg.parse_args()
    if args.pack:
        pack()
    file = (BASE if args.pack else DOC)/'cases.zip'
    result = summary(file)
    if not args.pack:
        require(json.loads(json.dumps(result))==read(DOC/'results.json'),'Summary changed')
    write(BASE/('results.json' if args.pack else 'recount.json'),result)
    print(result['splits']['hard']['x_pooled']['attribution'])
