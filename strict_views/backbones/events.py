"""Hold the first contested memory and the two proposals fixed for all crop encoders."""
import argparse
import gzip
import json
import numpy as np

from .common import V1, MODELS, SCALES, require
from .data import Study, REGIMES, TRUTH, N, STARTS, POLICIES, DIRECTIONS, save_or_compare
from .metrics import populations, accuracy, compare, interaction
from .replay import Paths
from ..conflicts import memory_at
from ..semantic_evidence import PAPER as PREVIOUS

PAIRS = ((0,0),(5,5),(6,6),(5,0),(0,5))
NAMES = ('clean','center','corners','old_masked','new_masked')


def events(study,omit,k,j):
    """Gather the actual last held view, including all same-label updates."""
    p = Paths(study.history[k],study.prob[j],study.pairs)
    mask = p.conflict&(p.old>=omit)&(p.new>=omit)
    gate = np.empty((3,3,N,2),np.float32)
    a = np.zeros((3,3,N),int)
    b = np.zeros_like(a)
    for s in range(3):
        ops = study.prev[omit,k,j,0,s]
        old = memory_at(p.history,ops,p.step)
        new = np.take_along_axis(p.history,p.step[...,None],axis=-1)[...,0]
        for t in range(3):
            rows = np.flatnonzero(mask[t])
            u = np.searchsorted(STARTS,old[t,rows])
            v = np.searchsorted(STARTS,new[t,rows])
            require(np.array_equal(p.prob[t,u].argmax(1),p.old[t,rows]) and
                    np.array_equal(p.prob[t,v].argmax(1),p.new[t,rows]),'Prior memory drift')
            loc = np.searchsorted(p.keys[t],u*N+v)
            require(np.array_equal(p.keys[t][loc],u*N+v),'Missing first pair')
            gate[s,t,rows] = study.gates[t][omit,j,s,loc]
            a[s,t,rows],b[s,t,rows] = u,v
    return p,mask,a,b,gate


def evaluate(packet,score):
    path,mask,a,b,gate = packet
    aa,bb = a[:,mask],b[:,mask]
    u,v = path.old[mask],path.new[mask]
    hit = np.broadcast_to(TRUTH,mask.shape)[mask]
    take,stay = gate[:,mask].transpose(2,0,1)
    names = ('gate','old','new','mean','gate_old','gate_new','unit')
    hits = {k:np.zeros((len(PAIRS),3,3,N),bool) for k in names}
    for i,(left,right) in enumerate(PAIRS):
        l,r = score[left],score[right]
        x,y = l[aa,v]-l[aa,u],r[bb,v]-r[bb,u]
        d = .5*(l[aa,v]+r[bb,v])-.5*(l[aa,u]+r[bb,u])
        for name,flag in zip(names,(take>=stay,x>=0,y>=0,d>=0,take+x>=stay,take+y>=stay,take+d>=stay)):
            hits[name][i][:,mask] = np.where(flag,v,u)==hit
    return hits


def summarize(all_hits,informative,sample):
    valid = informative&sample.mask
    result = {}
    for name,hits in all_hits.items():
        rows = {}
        for i,key in enumerate(NAMES):
            hit = {k:z[i:i+1] for k,z in hits.items()}
            wrong = (~hit['gate']&~hit['mean'])[:,:,valid]
            recoverable = wrong&(hit['old']|hit['new'])[:,:,valid]
            require(not (wrong&hit['unit'][:,:,valid]).any(),'Positive multiplier broke agreement')
            row = dict(accuracy={k:accuracy(z,sample,informative) for k,z in hit.items()},
                       both_wrong=int(wrong.sum()),one_view_correct=int(recoverable.sum()),
                       branches_differ=int((hit['gate']!=hit['mean'])[:,:,valid].sum()),
                       views_differ=int((hit['old']!=hit['new'])[:,:,valid].sum()))
            if key.endswith('_masked'):
                clear = 'new' if key=='old_masked' else 'old'
                row['added'] = compare(hit['mean'],hit[clear],sample,informative)
                row['gate_added'] = compare(hit['unit'],hit['gate_'+clear],sample,informative)
            rows[key] = row
        def clear(model,prefix=''):
            return np.stack([model[prefix+'new'][3],model[prefix+'old'][4]])
        ref = all_hits['r50v2']
        row = {}
        for key,prefix in [('mean',''),('unit','gate_')]:
            both = hits[key][3:]
            single = clear(hits,prefix)
            ref_single = clear(ref,prefix)
            row[key] = dict(both=accuracy(both,sample,informative),
                            single=accuracy(single,sample,informative),
                            added=compare(both,single,sample,informative),
                            added_vs_v2=interaction(both,single,ref[key][3:],ref_single,sample,informative),
                            vs_v2=compare(both,ref[key][3:],sample,informative),
                            old_minus_new=interaction(both[:1],single[:1],both[1:],single[1:],
                                                      sample,informative))
        rows['one_masked'] = row
        result[name] = rows
    return dict(n=int(valid.sum()),models=result)


def run(study):
    with gzip.open(PREVIOUS/'results.json.gz','rt') as f:
        previous = json.load(f)
    sample = populations()['hard_no_hatch']
    data = {}
    for omit,mode in enumerate(REGIMES):
        for k,path in enumerate(POLICIES):
            for j,direction in enumerate(DIRECTIONS):
                packet = events(study,omit,k,j)
                p,mask = packet[:2]
                informative = mask&((p.old==TRUTH)|(p.new==TRUTH))
                for i,scale in enumerate(SCALES):
                    hits = {name:evaluate(packet,study.scores[name][i,omit]) for name in MODELS}
                    if i==0:
                        hits[V1] = evaluate(packet,study.v1[omit])
                    result = summarize(hits,informative,sample)
                    block = data.setdefault(mode,{}).setdefault(scale,{}).setdefault(path,{})
                    block[direction] = result
                    if i==0:
                        ref = previous[mode][path][direction]['hard_no_hatch']['first']
                        for key in NAMES:
                            z = result['models'][V1][key]
                            require(result['n']==ref[key]['n'] and z['both_wrong']==ref[key]['both_wrong']
                                    and abs(z['accuracy']['unit']-ref[key]['accuracy']['unit'])<1.e-8,
                                    'First-conflict control changed')
        print(mode,'first conflicts checked',flush=True)
    return data


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local',action='store_true')
    local = parser.parse_args().local
    save_or_compare(run(Study(local)),'events',local)
