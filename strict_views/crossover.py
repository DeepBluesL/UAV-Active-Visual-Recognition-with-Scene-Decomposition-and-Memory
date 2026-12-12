"""Replay factorial gate/probability/path swaps and fit matched gate controls."""
from pathlib import Path

from .shadow import SAVE, PAPER, blocks, ids_for
from .protocol import (ROOT, DOCS, OUT, TEST, TRAIN, LABELS, HARD, SIMPLE, read, write,
                       digest, require, partition, bands)
from .active import (features, classify_region, configure, CACHE, REPEATS, region_graph,
                     Region, gate_examples, FeatureGate, seed_all, fit)
from active_evidence.model import gate_input
from active_evidence.experiment import Observations
import numpy as np
import torch

HIST = ROOT/'output/active_evidence_ablations'
CONTROLS = ('reproduction','preprocess','scenes82','buffered','strict_sorted','inside','outside',
            'inside_sorted','outside_sorted','matched')
CELLS = tuple(f'{g}{c}{p}' for g in (0,1) for c in (0,1) for p in (0,1))


class SortedGate(FeatureGate):
    """Keep both probability order statistics, removing direct class indexing."""
    def forward(self,x):
        z = x.clone()
        for lo in (135,275):
            z[:,lo:lo+5] = x[:,lo:lo+5].sort(descending=True).values
        return super().forward(z)


class Sample(Region):
    def __init__(self,scenes,obs,probs,regions,seed):
        self.device = torch.device('cuda')
        self.scenes = list(scenes)
        self.obs, self.p = obs,probs
        self.labels = torch.full((150*605,),-1,dtype=torch.long,device='cuda')
        self.starts = {}
        self.views = np.flatnonzero(regions[0]) if len(regions)==1 else np.arange(128)
        legal, nxt = region_graph(regions[0])
        for mask in regions[1:]:
            other, follow = region_graph(mask)
            require(not (legal & other).any(),'Overlapping inner bands')
            legal[mask], nxt[mask] = other[mask],follow[mask]
        self.legal = torch.as_tensor(legal,device='cuda')
        self.next = torch.as_tensor(nxt,device='cuda',dtype=torch.long)
        self.cost = torch.as_tensor(np.tile([10,20,30,40],6),device='cuda',dtype=torch.float32)
        rng = np.random.default_rng(seed+854)
        self.allowed = np.logical_or.reduce(regions)
        for scene in scenes:
            self.starts[scene] = (self.views if len(regions)==1 else
                    np.concatenate([rng.choice(np.flatnonzero(b),64,replace=False) for b in regions]))
        ids = ids_for(scenes,self.allowed)
        require(torch.isfinite(probs[ids]).all() and torch.isfinite(obs[ids]).all(),'Missing training data')
        self.labels[ids] = torch.as_tensor(LABELS[ids//605],device='cuda')
        require(self.allowed[nxt[self.allowed]].all(),'Out-of-region training targets')

    def ids(self,scenes):
        return torch.as_tensor(np.concatenate([605*(s-1)+self.starts[s] for s in scenes]),device='cuda')


def train_gate(data,seed,sorted_scores=False):
    seed_all(seed)
    gate = (SortedGate(2) if sorted_scores else FeatureGate(2)).cuda()
    x,y = gate_examples(data)
    require(torch.isfinite(x).all(),'Unobserved training row')
    loss = fit(gate,x,y)
    require(np.isfinite(loss[-1]['bce']),'Training diverged')
    return gate.eval()


def network(state):
    g = FeatureGate(2).cuda()
    g.load_state_dict(state)
    return g.eval()


def load_legacy(seed):
    file = HIST/f'final/seed_{seed}/gate2_full.pt'
    require(digest(file)==read(file.with_name('training.json'))['checkpoint_sha256']['gate2_full'],
            'Legacy gate changed')
    return network(torch.load(file,map_location='cpu',weights_only=True))


def paths(seed,meta):
    history = np.full((150,605,6),-1,dtype=np.int32)
    choices = np.full((150,605,5),-1,dtype=np.int8)
    for split,scenes in [('hard',HARD),('simple',SIMPLE)]:
        row, = [r for r in meta['artifacts'] if (r['seed'],r['split'],r['controller'],r['budget_m'])
                ==(seed,split,'gain_full',40)]
        file = HIST/row['path']
        require(digest(file)==row['sha256'],'Legacy rollout changed')
        with np.load(file) as z:
            h = z['history']
            require(np.array_equal(h[:,0],ids_for(scenes,np.ones(605,bool))),'Unpaired old starts')
            history[scenes-1] = h.reshape(-1,605,6)
            gate = z['gate_choices'][:,meta['gate_names'].index('gate2_full')]
            choices[scenes-1] = gate.reshape(-1,605,5)
    return history.reshape(-1,6),choices.reshape(-1,5)


def predict_rows(folder,rows,pixels,visible,expected):
    require(digest(folder/'upstream.pt')==expected,'Upstream checkpoint changed')
    table = torch.full((150*605,5),float('nan'),device='cuda')
    table[rows] = classify_region(folder/'upstream.pt',pixels,rows,visible)
    return table


def shadow_samples(folder,train,axis,f,obs,seed):
    parts = blocks(axis,f)
    meta = read(folder/'fit.json')
    require(meta['identity']['train']==train.tolist() and meta['identity']['plan']==digest(PAPER/'PLAN.md')
            and meta['identity']['script']==digest(Path(__file__).with_name('shadow.py'))
            and all(digest(folder/k)==v for k,v in meta['files'].items()), 'Shadow input mismatch')
    with np.load(folder/'probs.npz') as z:
        p,source,ids = z['p'],z['source'],z['ids']
    require(np.array_equal(ids,ids_for(train,parts[0]|parts[1])) and
            all(np.array_equal(s,np.flatnonzero(np.tile(mask,5))) for s,mask in zip(source,parts)),
            'Inner train/test violation')
    for j,kind in enumerate(('inside','outside')):
        idx = parts[1][ids%605].astype(int)^j
        table = torch.full((150*605,5),float('nan'),device='cuda')
        table[ids] = torch.as_tensor(p[idx,np.arange(len(ids))],device='cuda')
        yield kind,Sample(train,obs,table,parts,seed)


def train_confusion(data):
    ids = ids_for(data.scenes,data.allowed)
    y = data.labels[ids].cpu().numpy()
    p = data.p[ids].cpu().numpy()
    mask = p.sum(1)>0
    return np.bincount(5*y[mask]+p[mask].argmax(1),minlength=25).reshape(5,5)


@torch.inference_mode()
def trace(gate,obs,p,history):
    # A single gate and a single classifier remain active throughout the path.
    h = torch.as_tensor(history,device='cuda',dtype=torch.long)
    memory = h[:,0].clone()
    out = torch.full((len(h),5),-1,dtype=torch.int8,device='cuda')
    for t in range(1,6):
        rows = (h[:,t]>=0).nonzero().flatten()
        if not len(rows):
            continue
        a,b = memory[rows],h[rows,t]
        z = gate_input(obs[a],p[a],obs[b],p[b])
        require(torch.isfinite(z).all(),'Non-finite replay input')
        op = gate(z).argmax(1)
        op[p[a].sum(1)==0] = 0
        op[(p[b].sum(1)==0)|(h[rows,:t]==b[:,None]).any(1)] = 1
        out[rows,t-1] = op.to(torch.int8)
        memory[rows] = torch.where(op==0,b,a)
    return out.cpu().numpy()


def top1(table,h):
    x = table[np.maximum(h,0)].cpu().numpy()
    return np.where((h>=0)&(x.sum(2)>0),x.argmax(2),-1).astype(np.int8)


def maxdiff(a,b):
    return max(float((v-b.state_dict()[k]).abs().max()) for k,v in a.state_dict().items())


def run():
    configure()
    train,_,_ = partition(read(DOCS/'context_edges.json'))
    strict = read(DOCS/'active_fits.json')
    single = read(DOCS/'fits.json')
    require(digest(DOCS/'walks.npz')==strict['packet_sha256'] and
            digest(OUT/'split.json')==strict['identity']['split'] and
            all(digest(ROOT/path)==sha for path,sha in strict['identity']['code'].items()),
            'Strict inputs changed')
    require(digest(HIST/'results.json')==read(HIST/'verification.json')['results_sha256'],
            'Legacy manifest changed')
    legacy = read(HIST/'results.json')
    with np.load(DOCS/'walks.npz') as z:
        h, choices, stored = z['history'],z['choices'],z['p']
        require(z['runs'].tolist()==[f'{a}_{s}' for a,s in REPEATS] and np.array_equal(z['scenes'],TEST),
                'Run order changed')
    for name in ('clean.npy','boxes.npy'):
        require(digest(CACHE/name)==single['inputs']['pixels'][name],'Changed pixels')
    boxes = np.load(CACHE/'boxes.npy')[0]
    visible = boxes.reshape(-1,4).any(1)
    pixels = np.load(CACHE/'clean.npy',mmap_mode='r')
    obs,hashes = features(list(range(1,151)),boxes)
    raw = Observations(list(range(1,151)))
    obs0, p0 = raw.obs,raw.p
    del raw
    require(np.array_equal((p0.sum(1)>0).cpu().numpy(),visible),'Changed legacy visibility')
    out = SAVE/'cases'
    out.mkdir(parents=True,exist_ok=True)
    audit = {'plan':digest(PAPER/'PLAN.md'),'script':digest(Path(__file__)),
             'features':hashes,'old':digest(HIST/'results.json'),'strict':digest(DOCS/'active_fits.json'),
             'fits':{},'shadow':{}}
    for r,(axis,seed) in enumerate(REPEATS):
        old_h,old_choice = paths(seed,legacy)
        legacy_gate = load_legacy(seed)
        full = [np.ones(605,bool)]
        repro = train_gate(Sample(TRAIN,obs0,p0,full,seed),seed)
        preprocess = train_gate(Sample(TRAIN,obs,p0,full,seed),seed)
        gate82 = train_gate(Sample(train,obs,p0,full,seed),seed)
        for f in range(3):
            key = f'{axis}{f}_{seed}'
            allowed,held = bands(axis,f)
            starts = ids_for(TEST,held)
            use = np.tile(held,len(TEST))
            hh = np.stack((old_h[starts],h[r,use]))
            require(np.array_equal(hh[1,:,0],starts) and
                    np.all((hh<0)|(hh//605==starts[None,:,None]//605)),'Foreign start/scene')
            actual = OUT/'active'/key/'models.pt'
            require(digest(actual)==strict['runs'][key]['weights'],'Changed strict gate')
            gate = network(torch.load(actual,map_location='cpu',weights_only=True)['gate'])
            # Old trajectories can leave the held band. Extra test views are diagnostic only.
            trainids = ids_for(train,allowed)
            p1 = predict_rows(OUT/'runs'/key,trainids,pixels,visible,strict['identity']['upstream'][key])
            p1[starts] = torch.as_tensor(stored[r,use],device='cuda')
            extra = np.setdiff1d(hh[0][hh[0]>=0],starts)
            p1[extra] = classify_region(OUT/'runs'/key/'upstream.pt',pixels,extra,visible)
            require(np.array_equal(p1[starts].cpu().numpy(),stored[r,use]),
                    'Wrong outer classifier')
            strict_data = Sample(train,obs,p1,[allowed],seed)
            copy = train_gate(strict_data,seed)
            reproduction = [maxdiff(legacy_gate,repro),maxdiff(gate,copy)]
            require(max(reproduction)<1e-6, f'Gate reproduction failed {reproduction}')
            predictions = np.stack([[top1(p,path) for path in hh] for p in (p0,p1)])
            ops = np.stack([trace(g,x,p,path) for g,x in ((legacy_gate,obs0),(gate,obs))
                            for p in (p0,p1) for path in hh])
            require(np.array_equal(ops[0],old_choice[starts]) and
                    np.array_equal(ops[-1],choices[r,use]),'Endpoint decision mismatch')
            buffered = Sample(train,obs,p0,[allowed],seed)
            gates = {'reproduction':repro,'preprocess':preprocess,'scenes82':gate82,
                     'buffered':train_gate(buffered,seed),
                     'strict_sorted':train_gate(strict_data,seed,True)}
            counts = {'strict':train_confusion(strict_data),'buffered':train_confusion(buffered)}
            folder = SAVE/'shadow'/key
            audit['shadow'][key] = digest(folder/'fit.json')
            for kind,sample in shadow_samples(folder,train,axis,f,obs,seed):
                counts[kind] = train_confusion(sample)
                gates[kind] = train_gate(sample,seed)
                gates[kind+'_sorted'] = train_gate(sample,seed,True)
            if axis=='x' and seed==42:
                mk = f'matched{f}_42'
                pk = predict_rows(OUT/'runs'/mk,trainids,pixels,visible,
                                  single['fits'][mk]['sha256']['upstream.pt'])
                matched = Sample(train,obs,pk,[allowed],seed)
                gates['matched'] = train_gate(matched,seed)
                counts['matched'] = train_confusion(matched)
            require(set(gates)==set(CONTROLS[:len(gates)]),'Unexpected gate set')
            gates = {k:gates[k] for k in CONTROLS if k in gates}
            alt = np.stack([trace(g,obs0 if k=='reproduction' else obs,p1,hh[1])
                            for k,g in gates.items()])
            require(np.array_equal(alt[0],ops[3]), 'Historical retraining mismatch')
            dest = out/(key+'.npz')
            np.savez_compressed(dest,h=hh,top1=predictions,ops=ops,alt=alt,
                                controls=list(gates),cells=CELLS,**counts)
            torch.save({k:g.state_dict() for k,g in gates.items()},out/(key+'.pt'))
            audit['fits'][key] = {'packet':digest(dest),'weights':digest(out/(key+'.pt')),
                'max_weight_error':reproduction,'old_gate':digest(HIST/f'final/seed_{seed}/gate2_full.pt')}
            print(key, 'endpoint decisions identical, refit max weight errors',reproduction,flush=True)
    write(SAVE/'manifest.json',audit)


if __name__=='__main__':
    run()
