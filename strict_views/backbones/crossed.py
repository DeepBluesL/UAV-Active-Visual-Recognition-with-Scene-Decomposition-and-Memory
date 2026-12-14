"""Change target classifiers on fixed trajectories and explicitly vary proposal support."""
import argparse
import numpy as np

from .common import MODELS, SEEDS, OUT, PAPER, identity, sha, require, read, index_digest, bands
from .data import N, TRUTH, Study, POLICIES, extract, save_or_compare
from .metrics import populations, accuracy, compare
from .pooling import Visits, hit_array, pool_summary
from .replay import Paths, votes, BASIC, MASKED

CELLS = dict(clean=[0],masks=[1,2],center=[1],corners=[2])
RECIPES = ('common','split_lr','linear')


def additional(study,folder):
    extra = folder/'optimization'
    meta = read(extra/'manifest.json')
    require(len(meta['files'])==7 and meta['max_error']<1.e-5
            and all(sha(extra/p)==v for p,v in meta['files'].items()),'Changed supplement')
    fits,record = read(extra/'training.json'),read(extra/'predictions.json')
    origin = fits['origin']
    require(origin['inputs']==identity('optimization','vision','proposals')
            and origin['plan']==sha(PAPER/'OPTIMIZATION.md')
            and origin['original']==sha(folder/'classifiers.json')
            and record['training']==sha(extra/'training.json')
            and fits['isolated']==sha(extra/'isolated.npz')
            and len(fits['linear'])==12 and len(fits['split_lr'])==36,
            'Changed optimization protocol')
    for name in MODELS:
        for f in range(3):
            rows = index_digest(np.tile(bands('x',f)[0],5))
            lin = fits['linear'][f'{name}_x{f}']
            require(lin['rows']==rows and lin['inverse_temperature']>0,'Bad linear head')
            for seed in SEEDS:
                fit = fits['split_lr'][f'{name}_x{f}_{seed}']
                require(fit['rows']==rows and len(fit['loss'])==8 and np.isfinite(fit['loss']).all(),
                        'Bad split rate fit')
    for key in RECIPES[1:]:
        file = extra/(key+'.npz')
        prob = extract(file,'prob')
        require(sha(file)==record[key] and prob.shape==(4,1 if key=='linear' else 3,N,5)
                and np.allclose(prob.sum(-1),study.valid,atol=2.e-6) and (prob>=0).all(),
                'Bad supplementary probabilities')
        with np.load(extra/(key+'_gates.npz'),allow_pickle=False) as z:
            gates = [z[f'g{t}'] for t in range(3)]
        require(all(x.shape==y.shape and np.isfinite(x).all()
                    for x,y in zip(gates,study.transfer)),'Bad supplementary gates')
        yield key,(np.repeat(prob,3,axis=1) if key=='linear' else prob),gates


def match(left,right,sample):
    mask = sample.mask
    common = mask&left.conflict&right.conflict
    same = common&(left.old==right.old)&(left.new==right.new)&(left.step==right.step)
    return dict(both=int(common.sum()),same_step_ordered_labels=int(same.sum()),
                v2_only=int((mask&left.conflict&~common).sum()),
                other_only=int((mask&right.conflict&~common).sum()))


def context(visits,gate,sample):
    oracle = visits.truth_available()
    return dict(n=int(sample.mask.sum()),conflicts=int(visits.conflict[sample.mask].sum()),
                empty=int((~visits.mask&sample.mask).sum()),
                mean_visits=float(visits.count[sample.mask].mean()),
                available=int(oracle[sample.mask].sum()),
                ceiling=float(100*oracle[sample.mask].mean()),
                initial=accuracy(hit_array(visits.initial),sample),
                latest=accuracy(hit_array(visits.latest),sample),
                mean_upstream=accuracy(hit_array(visits.up),sample),
                gate=accuracy(gate,sample))


def table(study,prob,gates,name):
    scores = study.scores[name][0,0,list(MASKED)]
    return [votes(a,b,prob[t],gates[t],scores,0) for t,(a,b) in enumerate(study.pairs)]


def evaluate(study,target,prob,gates,samples,reference_paths=None):
    paths = [Paths(h,prob,study.pairs) for h in study.history]
    states = [Visits(path) for path in paths]
    out = {policy:{tag:{} for tag in samples} for policy in POLICIES}
    hits = {}
    for model in MODELS:
        tables = table(study,prob,gates,model)
        scores = study.scores[model][0,0,list(MASKED)]
        for k,policy in enumerate(POLICIES):
            visits = states[k]
            last,_ = paths[k].replay(tables,BASIC,3)
            hit = {key:z==TRUTH for key,z in last.items()}
            require(not (hit['unit']&~visits.truth_available()).any(),'Oracle exceeded')
            clean = visits.pool(scores[0])
            for tag,sample in samples.items():
                result = out[policy][tag]
                if model==MODELS[0]:
                    result['path'] = context(visits,hit['gate'][:1],sample)
                    if reference_paths is not None:
                        result['path']['match_v2'] = match(reference_paths[k],paths[k],sample)
                full = tag=='hard_no_hatch'
                row = {}
                for condition,ix in CELLS.items():
                    u,v = hit['unit'][ix],hit['verifier'][ix]
                    row[condition] = dict(unit=accuracy(u,sample),verifier=accuracy(v,sample))
                    if condition in ('clean','masks') and full:
                        row[condition].update(vs_gate=compare(u,hit['gate'][ix],sample),
                                              vs_verifier=compare(u,v,sample))
                if full or policy=='active18':
                    row['pool'] = pool_summary(visits,clean,hit['unit'][:1],sample,full)
                result[model] = row
            hits[policy,model] = hit['unit']
        del tables
    return out,hits,paths


def run(study,folder):
    samples = populations()
    record = {'historical':{}}
    for j,key in enumerate(('r18','r50')):
        record['historical'][key],_,_ = evaluate(
            study,key,study.prob[j],[g[0,j] for g in study.gates],samples)
    for recipe,prob,gates in [('common',study.upstream,study.transfer),*additional(study,folder)]:
        block = record[recipe] = {}
        reference = None
        hits = {}
        for i,target in enumerate(MODELS):
            block[target],hits[target],paths = evaluate(
                study,target,prob[i],[g[i] for g in gates],samples,reference)
            if i==0:
                reference = paths
        for target in MODELS:
            for path in POLICIES:
                for tag,sample in samples.items():
                    row = block[target][path][tag]
                    for model in MODELS:
                        # The unrestricted, verifier-only mean must be target independent.
                        if 'pool' in row[model]:
                            ref = record['historical']['r50'][path][tag][model]['pool']
                            require(row[model]['pool']['accuracy']['open']==ref['accuracy']['open'],
                                    'Target influenced unrestricted pooling')
                        if tag!='hard_no_hatch':
                            continue
                        for key in ('clean','masks'):
                            ix = CELLS[key]
                            pick = hits[target][path,model][ix]
                            row[model][key]['vs_same_target_v2'] = compare(
                                pick,hits[target][path,'r50v2'][ix],sample)
                            row[model][key]['vs_v2_target'] = compare(
                                pick,hits['r50v2'][path,model][ix],sample)
                            if model==target:
                                row[model][key]['vs_v2_diagonal'] = compare(
                                    pick,hits['r50v2'][path,'r50v2'][ix],sample)
            main = block[target]['active18']['hard_no_hatch']
            print(recipe,target,'coverage',round(main['path']['ceiling'],3),'clean',
                  [round(main[m]['clean']['unit'],3) for m in MODELS],flush=True)
        del hits
    return record


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local',action='store_true')
    local = parser.parse_args().local
    save_or_compare(run(Study(local),OUT if local else PAPER),'crossed',local)
