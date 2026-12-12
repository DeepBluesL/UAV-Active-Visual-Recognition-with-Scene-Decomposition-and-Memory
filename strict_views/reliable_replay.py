"""Closed-set two-candidate verification on fixed, previously observed trajectories."""
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from .reliable_fit import init, crop_embeddings, features, CACHE, DOC, SAVE
from .conflicts import STARTS, POLICIES, reference
from .crossover import network, trace
from .conflict_fit import OrderedGate
from .reliability import (OUT, PREVIOUS, METHODS, REGIMES, sources, verify_previous,
                          precision_prior)
from .protocol import TEST, bands, digest, read, write, require
from .active import gate_input


def choose_support(method, base, old, new, score_old, score_new, prior, available):
    """Apply a logit contrast to existing proposals. Never emit a third class."""
    def take(x, c):
        return x.gather(1,c[:,None]).flatten()
    if method == 'precision':
        extra = prior[new]-prior[old]
    elif method == 'own_frame':
        extra = take(score_new,new)-take(score_old,old)
    else:
        mean = (score_old+score_new)*.5
        extra = take(mean,new)-take(mean,old)
    eligible = (old != new) & available[old] & available[new]
    updated = torch.stack((base[:,0]+extra,base[:,1]),1)
    if method == 'visual_only':
        updated = torch.stack((extra,torch.zeros_like(extra)),1)
        # On agreements use the latest visible frame. Missing class support uses the base.
        base = torch.where((old == new)[:,None], torch.zeros_like(base), base)
    return torch.where(eligible[:,None],updated,base)


def gate_for(method, direct, ranked, prior, available):
    """The two blocks each contain obs[135], crop[5], projected[5], p[5]."""
    def gate(x):
        a,b = x[:,145:150], x[:,295:300]
        if method in ('swap_hp','swap_ss'):
            index = [1,0,2,3,4] if method=='swap_hp' else [0,1,3,2,4]
            a,b = a[:,index],b[:,index]
        inputs = gate_input(x[:,:135],a,x[:,150:285],b)
        net = direct if method in ('direct','direct_visual','swap_hp','swap_ss') else ranked
        base = net(inputs)
        if method in ('direct','sorted','swap_hp','swap_ss'):
            return base
        pos = 140 if method=='projected' else 135
        return choose_support(method,base,a.argmax(1),b.argmax(1),x[:,pos:pos+5],
                              x[:,pos+150:pos+155],prior,available)
    return gate


def visual_tables(mode, manifest, obs, crop, visible):
    table = torch.zeros((len(visible),10),device='cuda')
    for f in range(3):
        key = f'{mode}_x{f}'
        path = OUT/(key+'.pt')
        require(digest(path)==manifest['support'][key]['sha256'],'Changed verifier')
        weights = torch.load(path,map_location='cuda',weights_only=True)
        ids = STARTS[bands('x',f)[1][STARTS%605] & visible[STARTS]]
        for col, name in enumerate(('crop','projected')):
            params = weights[name]
            x = crop[ids] if col==0 else normalize(obs[ids,:128],dim=1)
            pred = x@params['coef']+params['bias']
            classes = params['classes']
            require(classes.tolist()==list(range(int(mode==REGIMES[1]),5)), 'Wrong support columns')
            table[torch.as_tensor(ids,device='cuda')[:,None],5*col+classes] = pred
    require(torch.isfinite(table[STARTS]).all(), 'Nonfinite held support')
    return table


@torch.inference_mode()
def replay():
    init()
    verify_previous()
    log = read(OUT/'fits.json')
    require(log['source']==sources() and len(log['fits'])==9 and len(log['support'])==6,
            'Training incomplete')
    boxes = np.load(CACHE/'boxes.npy')[0]
    visible = boxes.reshape(-1,4).any(1)
    obs, hashes = features(TEST.tolist(),boxes)
    require(hashes==read(SAVE/'test_features.json') and
            digest(SAVE/'test_features.json')==read(DOC/'fits.json')['test_features'], 'Changed features')
    pixels = np.load(CACHE/'clean.npy',mmap_mode='r')
    crop = crop_embeddings(pixels,STARTS[visible[STARTS]])
    h, scores, _ = reference()
    with np.load(PREVIOUS/'cross.npz') as z:
        previous = z['ops']
    # Each direction uses the opposite source from the test classifier.
    ops = np.full((2,3,2,len(METHODS),3,3,len(STARTS),5),-2,np.int8)
    support = []
    for omit,mode in enumerate(REGIMES):
        table = visual_tables(mode,log,obs,crop,visible)
        support.append(table[STARTS].cpu().numpy())
        full = torch.cat([obs,table],dim=1)
        available = torch.arange(5,device='cuda')>=omit
        for f in range(3):
            held = bands('x',f)[1]
            mask = held[STARTS%605]
            ids = STARTS[mask]
            for s in range(3):
                key = f'x{f}_{42+s}'
                file = OUT/(key+'.pt')
                require(digest(file)==log['fits'][key]['sha256'],'Changed source gate')
                states = torch.load(file,map_location='cpu',weights_only=True)
                for j,tag in enumerate(('50','18')):
                    name = mode+'_'+tag
                    direct = network(states[name][0])
                    ranked = OrderedGate(states[name][1],False).cuda().eval()
                    prior = torch.tensor(precision_prior(log['fits'][key][name]['confusion']),
                                         dtype=torch.float32,device='cuda')
                    gates = [gate_for(m,direct,ranked,prior,available) for m in METHODS]
                    for t in range(3):
                        p = torch.full((150*605,5),float('nan'),device='cuda')
                        p[ids] = torch.as_tensor(scores[j][t,mask],device='cuda')
                        for k,history in enumerate(h):
                            local = history[t,mask]
                            require(np.all((local<0) | held[local%605]), 'Crossed test band')
                            out = np.stack([trace(g,full,p,local) for g in gates])
                            if not omit:
                                control = previous[k,j,1-j,:,:,t][:,s][:,mask]
                                require(np.array_equal(out[:2],control[[0,2]]), 'Archived gate changed')
                            ops[omit,k,j,:,s,t][:,mask] = out
                print(mode,key,'paired',flush=True)
    require(np.isin(ops,[-1,0,1]).all(), 'Missing actions')
    path = OUT/'actions.npz'
    np.savez_compressed(path,ops=ops,support=np.stack(support))
    write(OUT/'replay.json',{'sha256':digest(path),'script':digest(Path(__file__)),
          'training':digest(OUT/'fits.json'),'policies':list(POLICIES),'methods':list(METHODS),
          'regimes':list(REGIMES),'source_controls_equal':True})


if __name__=='__main__':
    replay()
