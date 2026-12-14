"""Freeze scores for a NumPy-only recount, including held pairs for new classifiers."""
import numpy as np

from .. import fit
import torch
from ..active import features, gate_input
from ..conflict_fit import OrderedGate
from ..reliability import PAPER as PRIOR, REGIMES
from ..rq4 import STARTS, pairs, reference, PAPER as RQ4
from ..transfer_metrics import DOC as TRANSFER
from .common import (OUT, CACHE, MODELS, SCALES, SEEDS, TEST_LEVELS, TEST, bands, sha, identity,
                     CHECKPOINTS, cohort, validate_pixels, read, require, write, visible)
from .train import load_embeddings


def scores(name,heads,valid):
    result = np.zeros((2,2,len(TEST_LEVELS),len(STARTS),5),np.float32)
    logs = {}
    for i,scale in enumerate(SCALES):
        rows,x,q,log = load_embeddings(name,scale,True)
        idx = np.flatnonzero(valid[STARTS])
        require(np.array_equal(STARTS[idx],rows),'Held order changed')
        with np.load(OUT.parents[1]/'docs/adaptive_fusion/sharpness.npz') as z:
            require(np.allclose(q,z['sharpness'][:,idx],rtol=1e-5,atol=1e-5),
                    'Preprocessing mismatch')
        logs[scale] = log
        feat = torch.tensor(x,device='cuda')
        for omit,mode in enumerate(REGIMES):
            for f in range(3):
                key = f'{name}_{scale}_{mode}_x{f}'
                w,b = (torch.as_tensor(heads[key+'_'+p],device='cuda') for p in ('coef','bias'))
                require(w.shape==(CHECKPOINTS[name][2],5-omit),'Support mismatch')
                part = np.flatnonzero(bands('x',f)[1][rows%605])
                y = (feat[:,part]@w+b).cpu().numpy()
                result[i,omit][:,idx[part],omit:] = y
    require(np.isfinite(result).all() and
            np.all((result!=0).any(-1)==valid[STARTS]),'Coverage mismatch')
    return result,logs


def new_gates(proposed,original):
    """Only change the probabilities seen by the frozen source-18 ordered gate."""
    boxes = np.load(CACHE/'boxes.npy')[0]
    features_all,hashes = features(TEST.tolist(),boxes)
    require(hashes==read(OUT.parent/'gate_transfer/test_features.json')
            and sha(OUT.parent/'gate_transfer/test_features.json')
            ==read(TRANSFER/'fits.json')['test_features'],'Test observation drift')
    obs = features_all[STARTS]
    record = read(PRIOR/'fits.json')['fits']
    models = {}
    for f in range(3):
        for s,seed in enumerate(SEEDS):
            key = f'x{f}_{seed}'
            file = OUT.parent/'reliable_gate'/(key+'.pt')
            require(sha(file)==record[key]['sha256'],'Source gate changed')
            state = torch.load(file,map_location='cpu',weights_only=True)['all_train_18'][1]
            models[f,s] = OrderedGate(state,False).to('cuda').eval()
    histories,probs,_ = reference()
    packets = {}
    max_error = 0.
    for t in range(3):
        a,b = pairs(histories,t)
        gates = np.full((len(MODELS),3,len(a),2),np.nan,np.float32)
        for n,prob in enumerate([probs[1][t],*proposed[:,t]]):
            p = torch.as_tensor(prob,device='cuda')
            for f in range(3):
                held = bands('x',f)[1]
                ix = np.flatnonzero(held[STARTS[a]%605])
                require(held[STARTS[b[ix]]%605].all(),'Pair across bands')
                u,v = a[ix],b[ix]
                x = gate_input(obs[u],p[u],obs[v],p[v])
                for s in range(3):
                    vals = models[f,s](x).cpu().numpy()
                    if not n:
                        max_error = max(max_error,float(np.abs(vals-original[t][0,1,s,ix]).max()))
                    else:
                        gates[n-1,s,ix] = vals
        require(np.isfinite(gates).all() and max_error<1e-5,'Changed gate or incomplete coverage')
        packets[f'g{t}'] = gates
    return packets,max_error


@torch.inference_mode()
def run():
    fit.configure()
    validate_pixels('boxes.npy')
    cohort()
    fits = read(OUT/'fits.json')
    proposals = read(OUT/'proposal_log.json')
    require(fits['inputs']==identity('embed','vision','train') and fits['heads']==sha(OUT/'heads.npz')
            and proposals['source']==sha(OUT/'classifiers.json')
            and proposals['sha256']==sha(OUT/'proposals.npz'),'Changed fits or proposals')
    valid = visible()
    log = dict(inputs=identity('train','vision','embed','proposals','packet'),held={},
               files={},env=str(torch.__version__),models=list(MODELS),levels=list(TEST_LEVELS))
    with np.load(OUT/'heads.npz') as heads:
        for name in MODELS:
            vals,log['held'][name] = scores(name,heads,valid)
            path = OUT/(name+'.npz')
            np.savez_compressed(path,scores=vals)
            log['files'][path.name] = sha(path)
            print(name,vals.shape,path.stat().st_size,flush=True)
    with np.load(OUT/'proposals.npz') as z:
        prob = z['prob']
    require(np.array_equal((prob.sum(-1)>0),np.broadcast_to(valid[STARTS],prob.shape[:-1])),
            'Unknown proposal support')
    with np.load(RQ4/'evidence.npz') as z:
        gates,err = new_gates(prob,[z[f'g{t}'] for t in range(3)])
    path = OUT/'gates.npz'
    np.savez_compressed(path,**gates)
    for name in ('fits.json','heads.npz','classifiers.json','proposal_log.json','proposals.npz','gates.npz'):
        log['files'][name] = sha(OUT/name)
    log['gate_error'] = err
    write(OUT/'manifest.json',log)
    print('Source gate replay maximum discrepancy',err)


if __name__=='__main__':
    run()
