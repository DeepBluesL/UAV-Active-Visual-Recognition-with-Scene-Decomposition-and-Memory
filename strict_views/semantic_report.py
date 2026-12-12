"""Report endpoints and a fixed first conflict without counting repeated models as scenes."""
import argparse
import gzip
import json
import numpy as np

from .adaptive_fusion import PAPER as PARENT
from .semantic_evidence import OUT, PAPER, CONDITIONS
from .semantic_replay import replay, CENTRE, RULES
from .protocol import LABELS, HARD, SIMPLE, write, require
from .rq4 import STARTS
from .rq4_report import paired
from .conflict_report import Sample

SETS = {'masks':[5,6],'strips':[7,8,9,10],'detail':[0,1,2,3,4],
        **{str(k):[i] for i,k in enumerate(CONDITIONS)}}
CONTRASTS = [('SVC',b) for b in ('base','unit','gate','verifier','odds','fixed','sharp',
                                 'SC','SV','VC','wrong_map')]+[
                (k,'base') for k in ('S','V','C','VC')]+[('VC','unit')]
EXPOSURE = [('aug_SVC',k) for k in ('base','unit','aug_base','SVC','aug_VC','aug_SC','aug_SV')]
EXPOSURE += [('aug_base','base'),('aug_base','unit')]


def comparison(a,b,sample,mask=True):
    delta = a.astype(np.int8)-b.astype(np.int8)
    result = paired(delta.mean(0),sample,mask)
    use = delta[:,:,sample.mask&mask]
    result.update(rescued=int((use>0).sum()),harmed=int((use<0).sum()))
    return result


def first_summary(pred,frames,mask,y,sample):
    out = {}
    conditions = {'clean':[0],'center':[CENTRE],'corners':[6],'strips':[7,8,9,10],
                  'old_masked':[-2],'new_masked':[-1],'one_masked':[-2,-1]}
    for key,ix in conditions.items():
        ok = {k:pred[k][ix]==y for k in RULES}
        correct = {k:v[:,:,mask] for k,v in ok.items()}
        u,v = frames[:,ix][:,:,:,mask]
        different = u!=v
        hit = y[None,:].repeat(3,axis=0)[mask]
        disagree = correct['gate']!=correct['verifier']
        for name in ('base','SVC','aug_base','aug_SVC'):
            require(((correct[name]==correct['gate'])|disagree).all(),'Agreement changed')
        require(((u==hit)|(v==hit)|~different).all(),'Bad binary choice')
        def rates(condition):
            return dict(n=int(condition.sum()),accuracy={k:float(100*a[condition].mean())
                        for k,a in correct.items()})
        result = dict(n=int(mask.sum()),accuracy={k:float(100*a.mean()) for k,a in correct.items()},
                      views_differ=rates(different),branches_differ=rates(disagree),
                      both_wrong=int((~correct['gate']&~correct['verifier']).sum()),
                      view_accuracy=[float(100*(a==hit).mean()) for a in (u,v)])
        for rule in ('base','unit'):
            result['vs_'+rule] = comparison(ok['SVC'],ok[rule],sample,mask)
        result['aug_vs_base'] = comparison(ok['aug_SVC'],ok['aug_base'],sample,mask)
        if key=='one_masked':
            clean = np.stack((frames[1,-2],frames[0,-1]))==y
            masked = np.stack((frames[0,-2],frames[1,-1]))==y
            result['masked_vote'] = float(100*masked[:,:,mask].mean())
            result['clean_vote'] = float(100*clean[:,:,mask].mean())
            result['clean_when_different'] = float(100*clean[:,:,mask][different].mean())
            result['clean_vs_masked'] = comparison(clean,masked,sample,mask)
        out[key] = result
    return out


def evaluate(last,first,frames,supported,u,v,sample,prior,full):
    y = LABELS[STARTS//605]
    n = int(sample.mask.sum())
    correct = {k:z==y for k,z in last.items()}
    rates = {k:100*z[:,:,sample.mask].mean((1,2)) for k,z in correct.items()}
    results = {}
    for key,ids in SETS.items():
        acc = {k:float(r[ids].mean()) for k,r in rates.items()}
        if key in prior:
            for method,old in [('gate','gate'),('base','nested_joint'),('unit','unit'),
                               ('verifier','verifier'),('fixed','nested_fixed'),('sharp','sharpness')]:
                require(abs(acc[method]-prior[key]['accuracy'][old])<1e-8,
                        f'Changed control {key} {method}')
        pairs = (CONTRASTS if full or key in ('masks','strips') else CONTRASTS[:2])+EXPOSURE
        delta = {a+'_vs_'+b:comparison(correct[a][ids],correct[b][ids],sample) for a,b in pairs}
        augmented,baseline,extended,original = (correct[k][ids].astype(np.int8)
                for k in ('aug_SVC','aug_base','SVC','base'))
        delta['interaction'] = paired((augmented-baseline-extended+original).mean(0),sample,True)
        results[key] = dict(accuracy=acc,delta=delta)
    mask = sample.mask&supported&((u==y)|(v==y))
    return dict(starts=n,results=results,first=first_summary(first,frames,mask,y,sample))


def summarize(folder):
    with gzip.open(PARENT/'results.json.gz','rt',encoding='utf8') as file:
        prior = json.load(file)
    samples = {'hard_no_hatch':Sample(HARD[LABELS[HARD-1]!=0]),
               'simple_no_hatch':Sample(SIMPLE[LABELS[SIMPLE-1]!=0]),'hard_all':Sample(HARD)}
    record = {}
    for mode,path,direction,*args in replay(folder):
        result = record.setdefault(mode,{}).setdefault(path,{}).setdefault(direction,{})
        for tag,sample in samples.items():
            if tag=='hard_all' and mode=='omit_hatch_train':
                continue
            old = prior[mode][path][direction][tag]
            result[tag] = evaluate(*args,sample,old['conditions'],tag=='hard_no_hatch')
            require(result[tag]['first']['clean']['n']==old['first_n'],'Different first conflicts')
        row = result['hard_no_hatch']['results']['masks']['delta']['SVC_vs_base']
        print(mode,path,direction,round(row['pct'],4),np.round(row['ci'],4),flush=True)
    return record


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local',action='store_true')
    args = parser.parse_args()
    result = summarize(OUT if args.local else PAPER)
    if not args.local:
        with gzip.open(PAPER/'results.json.gz','rt',encoding='utf8') as file:
            require(result==json.load(file),'Recount differs')
    write(OUT/('results.json' if args.local else 'recount.json'),result)
