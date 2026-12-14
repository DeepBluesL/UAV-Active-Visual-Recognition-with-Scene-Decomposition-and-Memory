"""Independent count checks using absolute views instead of memory-step lookup tables."""
import argparse
import gzip
import json
import numpy as np

from ..protocol import HARD, LABELS, DOCS, components
from ..verify_fusion import trace, decisions_for_fold
from .common import (PAPER, OUT, MODELS, SCALES, SEEDS, TEST_LEVELS, TEST, bands, require,
                     sha, read, ROOT)
from .data import Study, REGIMES, N, STARTS, TRUTH
from .crossed import additional
from .readout import ViewReadout
from .pooling import Visits
from .replay import Paths

HOLD = np.isin(STARTS//605+1,HARD)&(TRUTH!=0)
Y = TRUTH[HOLD]
MAIN = ('active18','18to50','hard_no_hatch')
NAMED = ('gate','verifier','unit','fixed','adaptive','joint')


def dataset(folder,key):
    with gzip.open(folder/(key+'.json.gz'),'rt',encoding='utf8') as stream:
        return json.load(stream)


def indices(study,t,p):
    h = study.history[0][t,HOLD]
    labels = np.where(p.sum(1)>0,p.argmax(1),-1)
    views = np.where(h>=0,np.searchsorted(STARTS,h),-1)
    a,b = study.pairs[t]
    take = HOLD[a]&(labels[a]>=0)&(labels[b]>=0)
    return views,labels,take,a[take],b[take]


def replay(idx,p,raw,scores,omit=0,models=None,q=None):
    views,lab,mask,a,b = idx
    pairs = a*N+b
    ok = (lab[a]!=lab[b])&(lab[a]>=omit)&(lab[b]>=omit)
    folds = [np.flatnonzero(ok&bands('x',f)[1][STARTS[a]%605]) for f in range(3)]
    require(sum(map(len,folds))==int(ok.sum()),'Fold mismatch')
    n = len(NAMED) if models is not None else 3
    out = np.empty((n,len(scores),3,len(Y)),bool)
    r = np.flatnonzero(ok)
    x,y = a[r],b[r]
    for i,z in enumerate(scores):
        margin = ((z[x,lab[y]]+z[y,lab[y]])/2-(z[x,lab[x]]+z[y,lab[x]])/2)
        for s,seed in enumerate(SEEDS):
            accept,keep = raw[s,mask].T
            flags = np.tile(accept>=keep,(n,1))
            flags[1,r] = margin>=0
            flags[2,r] = accept[r]+margin>=keep[r]
            if models is not None:
                for f,ix in enumerate(folds):
                    m = models[f'{REGIMES[omit]}_18_x{f}_{seed}']
                    extra = dict(sharpness=m['models']['sharp'],joint=m['models']['joint'])
                    groups = (m,extra,dict(fixed=m['fixed'],joint=extra['joint']))
                    vals = decisions_for_fold((a[ix],b[ix]),p,accept[ix]-keep[ix],z,q[i],omit,groups)
                    flags[3:,ix] = vals[[0,1,3]]
            out[:,i,s] = trace(views,lab,pairs,flags)==Y
    return out


def check_primary(draw):
    """Direct reduction of the signed start-level observations to background components."""
    scenes = HARD[LABELS[HARD-1]!=0]
    g,ix = np.unique(components(read(DOCS/'context_edges.json'))[scenes-1],return_inverse=True)
    require(len(g)==19 and len(Y)==len(scenes)*605,'Different hard population')
    count = draw.reshape(-1,len(scenes),605).sum((0,2))
    num = np.bincount(ix,weights=count)
    den = np.bincount(ix)*605*np.prod(draw.shape[:-1])
    boot = np.random.default_rng(20261212).multinomial(len(g),[1./len(g)]*len(g),10000)
    return np.percentile(100*(boot@num)/(boot@den),[2.5,97.5])


def verify_endpoints(study,results):
    count = 0
    for omit,mode in enumerate(REGIMES):
        for scale_i,scale in enumerate(SCALES):
            ref = results[mode][scale][MAIN[0]][MAIN[1]][MAIN[2]]
            correct = {}
            for name in MODELS:
                raw = study.scores[name][scale_i,omit]
                fitted = study.fits[name+'_'+scale]['routers']
                out = []
                for t,p in enumerate(study.prob[1]):
                    idx = indices(study,t,p)
                    out.append(replay(idx,p,study.gates[t][omit,1],raw,omit,fitted,study.q))
                correct[name] = np.stack(out,3)
            levels = {'masks':[5,6],'detail':[0,1,2,3,4],'clean':[0],'center':[5],'corners':[6],
                      '64':[1],'32':[2],'16':[3],'8':[4]}
            for key,ids in levels.items():
                for name,hits in correct.items():
                    ref_row = ref[key][name]
                    for m,label in enumerate(NAMED):
                        block = hits[m,ids]
                        expected = round(block.size*ref_row['accuracy'][label]/100)
                        require(block.sum()==expected,f'{key} {name} {label} count drift')
                        count += 1
                    if name=='r50v2':
                        continue
                    d = hits[2,ids].astype(np.int8)-correct['r50v2'][2,ids]
                    comp = ref_row['delta']['vs_v2']
                    require(np.allclose(100*d.mean((0,3)),comp['grid'],atol=1e-10,rtol=0)
                            and (d>0).sum()==comp['rescued'] and (d<0).sum()==comp['harmed'],
                            'Paired unit contrast drift')
                    if key=='masks':
                        require(np.allclose(check_primary(d),comp['ci'],atol=1e-10,rtol=0),
                                'Cluster bootstrap drift')
    print(count,'terminal counts reproduced, paired seed grids and mask intervals verified',flush=True)


def pooled(idx,z):
    """Online accumulation with no access to policy labels beyond already visited views."""
    views,lab,_,_,_ = idx
    acc = np.zeros((len(views),5),float)
    proposals = np.zeros_like(acc,bool)
    for j,frame in enumerate(views.T):
        r = np.flatnonzero((frame>=0)&(lab[frame]>=0)&~(views[:,:j]==frame[:,None]).any(1))
        acc[r] += z[frame[r]]
        proposals[r,lab[frame[r]]] = True
    valid = proposals.any(1)
    limited = np.where(proposals,acc,-np.inf).argmax(1)
    return np.stack([valid&(acc.argmax(1)==Y),valid&(limited==Y),
                     proposals[np.arange(len(Y)),Y]])


def verify_grid(study,folder,results):
    count = 0
    for recipe,prob,gates in [('common',study.upstream,study.transfer),*additional(study,folder)]:
        for i,target in enumerate(MODELS):
            ref = results[recipe][target][MAIN[0]][MAIN[2]]
            entries = [indices(study,t,p) for t,p in enumerate(prob[i])]
            for name in MODELS:
                z = study.scores[name][0,0,[0,5,6]]
                out = np.stack([replay(entries[t],p,gates[t][i],z) for t,p in enumerate(prob[i])],3)
                for row,cols in [('clean',[0]),('masks',[1,2])]:
                    for m,k in [(1,'verifier'),(2,'unit')]:
                        y = out[m,cols]
                        require(y.sum()==round(y.size*ref[name][row][k]/100),'Transfer count drift')
                        count += 1
                a,b,c = np.concatenate([pooled(ix,z[0]) for ix in entries],axis=1)
                data = ref[name]['pool']
                require(c.sum()==ref['path']['available'] and
                        a.sum()==round(a.size*data['accuracy']['open']/100) and
                        b.sum()==round(b.size*data['accuracy']['restricted']/100) and
                        (a&~b).sum()==data['rescued_outside'] and
                        (b&~a).sum()==data['harmed_inside'],'Pool comparison mismatch')
    ref = results['historical']['r50'][MAIN[0]][MAIN[2]]
    scores = study.scores['convnext'][0,0,0]
    z = np.stack([pooled(indices(study,t,p),scores) for t,p in enumerate(study.prob[1])],1)
    d = z[0].astype(np.int8)-z[1]
    effect = ref['convnext']['pool']['open_vs_restricted']
    require((d>0).sum()==effect['rescued'] and (d<0).sum()==effect['harmed']
            and np.allclose(check_primary(d),effect['ci'],atol=1e-10,rtol=0),
            'Primary proposal-set effect changed')
    print(count,'crossed counts and all 48 proposal-set cells verified',flush=True)


def verify_stream(study, folder):
    """Run the public episode API instead of vectorized aggregation on all primary starts."""
    logits = study.scores['convnext'][0, 0, 0]
    path = Paths(study.history[0], study.prob[1], study.pairs)
    visits = Visits(path)
    expected = visits.pool(logits)
    expected['mean_upstream'] = visits.up
    count = 0
    for t, history in enumerate(study.history[0]):
        for i in np.flatnonzero(HOLD):
            memory = ViewReadout()
            for absolute in history[i]:
                if absolute < 0:
                    break
                ix = np.searchsorted(STARTS, absolute)
                if study.valid[ix]:
                    memory.observe(absolute % 605, logits[ix], study.prob[1][t, ix])
                else:
                    memory.observe(absolute % 605)
            actual = memory.decide()
            require(memory.count == visits.count[t, i] and set(actual) == set(expected)
                    and all(z == expected[k][t, i] for k, z in actual.items()),
                    'Online and offline decisions disagree')
            count += len(actual)
    data = dataset(folder, 'diagnostics')['views']['active18']
    require(data['visits'] == np.bincount(visits.count[:, HOLD].ravel(), minlength=7).tolist(),
            'Changed path lengths')
    print(count, 'online predictions matched the batch implementation', flush=True)


def verify_scores(study, folder):
    """Independent equal-log-score replay on the full Swin-T / ConvNeXt stress panel."""
    path = folder / 'stress_inputs.npz'
    log = read(folder / 'stress_inputs.json')
    require(sha(path) == log['sha256'] and log['source'] == sha(folder / 'manifest.json'),
            'Stress inputs changed')
    ref = dataset(folder, 'stress')['swin']['convnext']['active18']
    with np.load(path, allow_pickle=False) as packet:
        damage = packet['prob'][:, MODELS.index('swin')]
    new = study.upstream[MODELS.index('swin')]
    views = study.history[0][:, HOLD]
    idx = np.searchsorted(STARTS, np.maximum(views, 0))
    masks = (views >= 0) & study.valid[idx]
    for j in range(1, views.shape[2]):
        masks[:, :, j] &= ~(views[:, :, :j] == views[:, :, j, None]).any(2)
    count = 0
    for side in ('verifier', 'upstream', 'both'):
        for j, level in enumerate(TEST_LEVELS):
            if not j and side != 'verifier':
                continue
            key = f'{side}_{level}' if j else 'clean'
            p = new if not j or side == 'verifier' else damage[j-1]
            z = study.scores['convnext'][0, 0, 0 if side == 'upstream' else j]
            logp = np.log(p.astype(float).clip(min=1.e-12))
            vals = (logp + z)[np.arange(3)[:, None, None], idx]
            pred = np.where(masks[..., None], vals, 0).sum(2).argmax(2)
            n = int(((pred == Y) & masks.any(2)).sum())
            require(n == round(pred.size * ref[key][MAIN[2]]['accuracy']['equal'] / 100),
                    'Independent equal-score count mismatch')
            count += 1
    print(count, 'stress conditions checked by direct accumulation', flush=True)
    with np.load(folder / 'resolution_scores.npz', allow_pickle=False) as packet:
        augmented = packet['scores'][MODELS.index('convnext')]
    control = dataset(folder, 'resolution')['swin']['convnext']
    for j, level in enumerate(TEST_LEVELS):
        key = f'both_{level}' if j else 'clean'
        p = damage[j-1] if j else new
        u = np.log(p.astype(float).clip(min=1.e-12))
        hits = []
        for z in (study.scores['convnext'][0, 0, j], augmented[j]):
            s = (u + z)[np.arange(3)[:, None, None], idx]
            y = np.where(masks[..., None], s, 0).sum(2).argmax(2)
            hits.append((y == Y) & masks.any(2))
        d = hits[1].astype(np.int8) - hits[0]
        expected = control[key][MAIN[2]]['delta']['augmented_vs_original']
        require((d > 0).sum() == expected['rescued'] and (d < 0).sum() == expected['harmed']
                and np.allclose(check_primary(d), expected['ci'], atol=1.e-10, rtol=0),
                'Resolution fit effect or interval changed')
    print('Seven matched resolution effects and intervals verified', flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local',action='store_true')
    local = parser.parse_args().local
    folder = OUT if local else PAPER
    if not local:
        for path,digest in read(PAPER/'checksums.json').items():
            require(sha(ROOT/path)==digest,f'Changed research file {path}')
    study = Study(local)
    verify_endpoints(study,dataset(folder,'endpoints'))
    verify_grid(study,folder,dataset(folder,'crossed'))
    verify_stream(study,folder)
    verify_scores(study,folder)
