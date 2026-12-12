"""Refit the repository's two-way gate and movement controller on disjoint regions."""
import argparse
from pathlib import Path

from .fit import configure, code_identity
from .protocol import (ROOT, OUT, DOCS, GRID, LABELS, TEST, SEEDS, bands, digest,
                       plan, read, write, require, claim_guard, PRETRAINED)
from .prepare import CACHE, identity
import numpy as np
import torch
from torch.nn import functional as F

from active_evidence.experiment import (CONFIG, exploration_action, fit, rollout, seed_all)
from active_evidence.ablation_model import FeatureGain, FeatureGate
from active_evidence.model import candidates, classify, gate_input, state_input
from demo.classifier import MEAN, STD, ResNet18
from map_baseline.environment import LEGAL, NEXT, RANGES, GRID as REPO_GRID

BASE = OUT / 'active'
REPEATS = [(axis, s) for axis in ('x', 'y') for s in SEEDS[axis]]
COST = 0.001
BUDGET = 40
ENCODER = '0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a'
SAM = 'ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912'


def region_graph(region):
    """Mask endpoints and redirect all invalid candidate targets to self."""
    valid = LEGAL & region[:, None] & region[NEXT]
    nxt = np.where(valid, NEXT, np.arange(605)[:, None])
    require(valid[region, :24].any(1).all() and valid[region, 24].all(), 'No legal move')
    require(region[nxt[region]].all(), 'Target crosses a boundary')
    return valid, nxt


def features(scenes, boxes):
    """Read only frozen per-image features, checking raw/SAM pairs and annotations."""
    pins = read(DOCS/'sources.json')
    rng = np.random.default_rng(CONFIG['projection_seed'])
    proj = torch.tensor(rng.standard_normal((2048,64))/np.sqrt(2048),
                        device='cuda', dtype=torch.float32)
    obs = torch.full((150,605,135), float('nan'), device='cuda')
    hashes = {}
    for s in scenes:
        raw = None
        for j, name in enumerate(('map','ibe_map')):
            path = ROOT/f'output/{name}/cache/scenes/{s:03d}.npz'
            meta = read(path.with_suffix('.json'))
            sign = meta['signature']
            require(meta['scene']==s and sign['pretrained_sha256']==ENCODER and
                    sign['source']['annotation_sha256']==pins[str(s)]['annotations'] and
                    meta['npz_sha256']==digest(path), f'Changed features {path}')
            if j:
                require(meta['raw_npz_sha256']==raw and
                        sign['preprocess']['scene_decomposition']['checkpoint_sha256']==SAM,
                        'SAM cache provenance mismatch')
            raw = meta['npz_sha256']
            hashes[f'{name}/{s}'] = raw
            with np.load(path, allow_pickle=False) as z:
                labels, views, _ = zip(*(identity(n) for n in z['names']))
                require(set(labels)=={LABELS[s-1]} and np.array_equal(views,np.arange(605)) and
                        np.array_equal(z['positions'],GRID) and
                        np.array_equal(z['visible'],boxes[s-1].any(1)) and
                        np.array_equal(z['boxes'][z['visible']], boxes[s-1,z['visible']]),
                        f'Feature row mismatch {path}')
                # The old "probs" field is deliberately never loaded.
                f = torch.as_tensor(z['features'], device='cuda', dtype=torch.float32)
                obs[s-1,:,64*j:64*(j+1)] = F.layer_norm(f,(2048,)) @ proj
        obs[s-1,:,128:132] = torch.tensor(boxes[s-1]/256., device='cuda')
        obs[s-1,:,132:] = torch.tensor(GRID/100., device='cuda')
    return obs.view(-1,135), hashes


@torch.inference_mode()
def classify_region(weights, pixels, ids, visible):
    net = ResNet18(5)
    net.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    net.to('cuda',memory_format=torch.channels_last).eval()
    mean, std = (torch.as_tensor(x,device='cuda') for x in (MEAN,STD))
    p = torch.zeros((len(ids),5),device='cuda')
    rows = np.flatnonzero(visible[ids])
    for lo in range(0,len(rows),192):
        part = rows[lo:lo+192]
        x = torch.as_tensor(pixels[ids[part]],device='cuda').permute(0,3,1,2).float()/255.
        p[part] = net((x-mean)/std).softmax(1)
    return p


class Region:
    """Expose only permitted scene-view rows, with absolute IDs for audit."""
    def __init__(self, scenes, region, obs, pixels, visible, weights, training):
        self.device = torch.device('cuda')
        self.scenes = scenes
        self.views = np.flatnonzero(region)
        legal, nxt = region_graph(region)
        self.legal = torch.tensor(legal,device='cuda')
        self.next = torch.tensor(nxt,device='cuda',dtype=torch.long)
        self.cost = torch.tensor(RANGES*10,device='cuda',dtype=torch.float32)
        ids = self.ids(scenes)
        self.obs = torch.full_like(obs,float('nan'))
        self.obs[ids] = obs[ids]
        self.p = torch.full((150*605,5),float('nan'),device='cuda')
        self.p[ids] = classify_region(weights,pixels,ids.cpu().numpy(),visible)
        require(torch.isfinite(self.obs[ids]).all() and torch.isfinite(self.p[ids]).all(),
                'Invalid active observations')
        self.labels = torch.full((150*605,),-100,device='cuda',dtype=torch.long)
        if training:
            self.labels[ids] = torch.tensor(LABELS,device='cuda')[ids//605]
            self.correct = torch.zeros_like(self.labels,dtype=torch.bool)
            self.correct[ids] = classify(self.p[ids])==self.labels[ids]

    def ids(self, scenes):
        require(set(scenes)<=set(self.scenes),'Scene outside current partition')
        ids = 605*(np.array(scenes)[:,None]-1)+self.views
        return torch.as_tensor(ids.ravel(),device='cuda')

    def following(self, ids):
        return ids[:,None]//605*605+self.next[ids%605]


@torch.no_grad()
def gate_examples(data):
    # Mirrors active_evidence.histories, sampling from the allowed rows only.
    count = CONFIG['starts_per_scene']
    require(len(data.views)>=count,'Insufficient eligible history starts')
    ids = torch.cat([data.ids([s])[torch.randperm(len(data.views),device='cuda')[:count]]
                     for s in data.scenes])
    old, prob = data.obs[ids], data.p[ids]
    seen, xs, ys = ids[:,None], [], []
    row = torch.arange(len(ids),device='cuda')
    for t in range(CONFIG['history_moves']):
        action = exploration_action(data,ids,t)
        require(data.legal[ids%605,action].all(),'Illegal training step')
        ids = data.following(ids)[row,action]
        repeated = (seen==ids[:,None]).any(1)
        new, p = data.obs[ids], data.p[ids]
        xs.append(gate_input(old,prob,new,p))
        ps = candidates(prob,p)
        ys.append(classify(ps[:,:2])==data.labels[ids,None])
        op = torch.randint(3,(len(ids),),device='cuda')
        op = torch.where((prob.sum(1)==0)&(p.sum(1)>0),0,op)
        op = torch.where((p.sum(1)==0)|repeated,1,op)
        old = torch.stack((new,old,(new+old)/2),1)[row,op]
        prob = ps[row,op]
        seen = torch.cat((seen,ids[:,None]),1)
    return torch.cat(xs),torch.cat(ys)


def train_models(data,seed):
    seed_all(seed)
    gate = FeatureGate(2).cuda()
    x,y = gate_examples(data)
    require(torch.isfinite(x).all(),'Training history escaped the permitted views')
    gate_loss = fit(gate,x,y)
    gain = FeatureGain().cuda()
    ids = data.ids(data.scenes)
    nxt = data.following(ids)
    require((data.labels[nxt]>=0).all(),'Invalid movement target')
    gain_loss = fit(gain,state_input(data.obs[ids],data.p[ids]),
                    data.correct[nxt],data.legal[ids%605])
    losses = {'gate':gate_loss[-1]['bce'],'gain_final':gain_loss[-1]['bce']}
    require(np.isfinite(list(losses.values())).all(),'Training diverged')
    return {'gate':gate,'gain_final':gain}, losses


def inputs():
    require(np.array_equal(GRID,REPO_GRID),'Inconsistent grid')
    seal = read(CACHE/'complete.json')
    for key in ('boxes.npy','clean.npy'):
        require(digest(CACHE/key)==seal['pixels'][key],'Pixel inputs changed')
    boxes = np.load(CACHE/'boxes.npy')[0]
    design = read(OUT/'split.json')
    import json
    require(design==json.loads(json.dumps(plan(boxes.any(-1)))) and
            digest(OUT/'split.json')==seal['split_sha256'],'Split changed')
    checked = read(OUT/'checked/fits.json')
    require(checked['inputs']==seal,'Run the single-frame packet verification first')
    code = code_identity()
    code.update({p:digest(ROOT/p) for p in ('strict_views/active.py','docs/strict_views/ACTIVE.md',
                'active_evidence/experiment.py','active_evidence/model.py',
                'active_evidence/ablation_model.py','map_baseline/environment.py')})
    upstream = {}
    for axis,seed in REPEATS:
        for fold in range(3):
            name = f'{axis}{fold}_{seed}'
            record = checked['fits'][name]
            folder = OUT/'runs'/name
            meta = record['identity']
            require(meta['pretrained']==PRETRAINED and meta['code']==code_identity() and
                    meta['plan_sha256']==seal['split_sha256'] and
                    (meta['axis'],meta['seed'],meta['fold'])==(axis,seed,fold) and
                    digest(folder/'upstream.pt')==record['sha256']['upstream.pt'] and
                    digest(folder/'probabilities.npz')==record['sha256']['probabilities.npz'],
                    f'Unverified classifier {name}')
            with np.load(folder/'probabilities.npz') as z:
                allowed,_ = bands(axis,fold)
                require(np.array_equal(z['up_fit_ids'],np.flatnonzero(np.tile(allowed,5))),
                        'Upstream overlap')
            upstream[name] = record['sha256']['upstream.pt']
    spec = {'code':code,'split':seal['split_sha256'],'upstream':upstream,
            'training':design['training_scenes'],'budget':BUDGET,'cost':COST,
            'torch':str(torch.__version__),'device':torch.cuda.get_device_name()}
    return boxes, spec


def run():
    configure()
    boxes, spec = inputs()
    pixels = np.load(CACHE/'clean.npy',mmap_mode='r')
    visible = boxes.reshape(-1,4).any(1)
    log = {}
    BASE.mkdir(parents=True,exist_ok=True)
    # Finish every fit before opening any test feature bundle.
    for training in (True, False):
        scenes = spec['training'] if training else TEST.tolist()
        obs, hashes = features(scenes,boxes)
        for axis,seed in REPEATS:
            for fold in range(3):
                name = f'{axis}{fold}_{seed}'
                path = BASE/name
                path.mkdir(parents=True,exist_ok=True)
                ident = {'name':name,'inputs':spec,'training_features':hashes}
                manifest = path/'training.json'
                if training and manifest.exists():
                    saved = read(manifest)
                    require(saved['identity']==ident and digest(path/'models.pt')==saved['weights'],
                            'Stored active fit changed')
                    continue
                region = bands(axis,fold)[0 if training else 1]
                weights = OUT/'runs'/name/'upstream.pt'
                data = Region(scenes,region,obs,pixels,visible,weights,training)
                if training:
                    models, losses = train_models(data,seed)
                    torch.save({k:m.state_dict() for k,m in models.items()},path/'models.pt')
                    write(manifest,{'identity':ident,'weights':digest(path/'models.pt'),
                                    'final_bce':losses})
                    print(name,'trained',flush=True)
                else:
                    require(digest(path/'models.pt')==read(manifest)['weights'],'Weights changed')
                    models = {'gate':FeatureGate(2).cuda(),'gain_final':FeatureGain().cuda()}
                    states = torch.load(path/'models.pt',map_location='cuda',weights_only=True)
                    for key,model in models.items():
                        model.load_state_dict(states[key])
                        model.eval()
                    # Evaluator labels are placeholders. No test truth enters either pass.
                    def evaluate():
                        return rollout(data,scenes,models,'gain_final',BUDGET,COST,seed)
                    first = evaluate()
                    data.labels.fill_(777)
                    second = evaluate()
                    for k in first:
                        if k!='labels':
                            require(np.array_equal(first[k],second[k]),f'Label-dependent {k}')
                    require((first['labels']==-100).all() and (second['labels']==777).all(),
                            'Label replacement did not run')
                    file = path/'walk.npz'
                    np.savez_compressed(file,history=first['history'].astype(np.int32),
                        choices=first['gate_choices'].astype(np.int8),
                        distance=first['distance_m'].astype(np.uint8),
                        p=data.p[data.ids(scenes)].cpu().numpy(),
                        direct=first['predictions'].astype(np.int8))
                    log[name] = {'walk':digest(file),'weights':digest(path/'models.pt'),
                                 'training':digest(manifest),'label_replay':True}
                del data, models
        del obs
        spec_key = 'train' if training else 'test'
        write(BASE/(spec_key+'_features.json'),hashes)
    write(BASE/'runs.json',{'identity':spec,'runs':log,
                            'features':{k:digest(BASE/(k+'_features.json')) for k in ('train','test')}})
    print('Completed all 12 active folds and label substitutions.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope',default='same_asset')
    claim_guard(parser.parse_args().scope)
    run()
