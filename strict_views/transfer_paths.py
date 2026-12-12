"""Post hoc control for the classifier used by the one-step acquisition policy."""
from pathlib import Path

from .transfer import init, model, predict50
from .transfer_metrics import SAVE, DOC, TASKS
from .protocol import ROOT, OUT, DOCS, TEST, bands, read, write, require, digest
from .prepare import CACHE
from .active import (features, classify_region, Region, region_graph, FeatureGain, FeatureGate,
                     train_models, rollout, BUDGET, COST)
from .crossover import Sample, network, maxdiff, trace
from .shadow import ids_for
from active_evidence.model import classify
from map_baseline.environment import RANGES
import numpy as np
import torch


class TestRegion(Region):
    def __init__(self,obs,p,mask):
        self.scenes = TEST.tolist()
        self.device = torch.device('cuda')
        self.views = np.flatnonzero(mask)
        self.legal,self.next = [torch.as_tensor(v,device='cuda') for v in region_graph(mask)]
        self.cost = torch.tensor(RANGES*10,device='cuda',dtype=torch.float32)
        self.labels = torch.full((150*605,),-100,dtype=torch.long,device='cuda')
        self.obs = torch.full_like(obs,float('nan'))
        ids = self.ids(self.scenes)
        self.obs[ids],self.p = obs[ids],p


def run():
    scenes,ref,info = init()
    checked = read(SAVE/'fits.json')
    require(checked['sha256']==digest(SAVE/'decisions.npz'),'Original packet changed')
    pixels = np.load(CACHE/'clean.npy',mmap_mode='r')
    boxes = np.load(CACHE/'boxes.npy')[0]
    visible = boxes.reshape(-1,4).any(1)
    obs,hashes = features(scenes.tolist(),boxes)
    require(hashes==read(SAVE/'train_features.json'),'Training observations changed')
    log = {'plan':digest(DOC/'PATH_CHECK.md'),'code':digest(Path(__file__)),
           'source':checked['sha256'],'folds':{}}
    for seed,f in TASKS:
        key = f'x{f}_{seed}'
        folder = SAVE/key
        record = checked['fits'][key]
        require(record['identity']['source']==info and
                all(digest(folder/k)==v for k,v in record['files'].items()),'Base fit changed')
        original = OUT/'active'/key/'models.pt'
        path = OUT/'runs'/key/'upstream.pt'
        require(digest(path)==ref['identity']['upstream'][key] and
                digest(original)==ref['runs'][key]['weights'],'R18 control changed')
        allowed,_ = bands('x',f)
        rows = ids_for(scenes,allowed)
        p18 = torch.full((150*605,5),float('nan'),device='cuda')
        p18[rows] = classify_region(path,pixels,rows,visible)
        p50 = predict50(model(seed,folder/'r50.pt'),pixels,rows,visible)
        gates = torch.load(folder/'gates.pt',map_location='cpu',weights_only=True)
        for i,p in enumerate([p18,p50]):
            data = Sample(scenes,obs,p,[allowed],seed)
            data.correct = torch.zeros_like(data.labels,dtype=torch.bool)
            data.correct[rows] = classify(p[rows])==data.labels[rows]
            # Rerun the identical gate fit to position the optimizer RNG for gain training.
            models,_ = train_models(data,seed)
            require(maxdiff(network(gates[3*i]),models['gate'])==0,'Gate pairing failed')
            if i==0:
                gain = FeatureGain().cuda()
                gain.load_state_dict(torch.load(original,map_location='cpu',weights_only=True)['gain_final'])
                require(maxdiff(gain,models['gain_final'])==0,'R18 movement weights not reproduced')
            else:
                torch.save(models['gain_final'].state_dict(),folder/'gain50.pt')
        log['folds'][key] = {'gain_sha256':digest(folder/'gain50.pt'),'control_max_error':0}
        print(key,'matched movement controls',flush=True)
    del obs
    obs,hashes = features(TEST.tolist(),boxes)
    require(hashes==read(SAVE/'test_features.json'),'Changed test observations')
    with np.load(DOCS/'walks.npz') as z:
        p18 = z['p'][:3]
    packet = {}
    with np.load(SAVE/'decisions.npz') as predictions:
        for seed,f in TASKS:
            key = f'x{f}_{seed}'
            folder = SAVE/key
            test = bands('x',f)[1]
            ids = ids_for(TEST,test)
            require(np.array_equal(predictions[key+'_ids'],ids),'Wrong prediction rows')
            gates = torch.load(folder/'gates.pt',map_location='cpu',weights_only=True)
            gain = FeatureGain().cuda()
            gain.load_state_dict(torch.load(folder/'gain50.pt',map_location='cpu',weights_only=True))
            models = {'gate':network(gates[3]),'gain_final':gain.eval()}
            p = torch.full((150*605,5),float('nan'),device='cuda')
            p[ids] = torch.as_tensor(predictions[key+'_p50'],device='cuda')
            region = TestRegion(obs,p,test)
            a = rollout(region,region.scenes,models,'gain_final',BUDGET,COST,seed)
            region.labels.fill_(777)
            b = rollout(region,region.scenes,models,'gain_final',BUDGET,COST,seed)
            require(all(np.array_equal(a[k],b[k]) for k in a if k!='labels') and
                    (a['labels']==-100).all() and (b['labels']==777).all(),'Label isolation failed')
            history = a['history'].astype(np.int32)
            require(np.array_equal(history[:,0],ids) and np.all((history<0)|test[history%605]),
                    'Unexpected evaluation path')
            require(np.array_equal(trace(models['gate'],obs,p,history),a['gate_choices']),
                    'R50 decision replay failed')
            p[ids] = torch.as_tensor(p18[seed-42,np.tile(test,len(TEST))],device='cuda')
            ops = trace(network(gates[0]),obs,p,history)
            packet[key+'_h'] = history
            packet[key+'_ops'] = np.stack([ops,a['gate_choices']]).astype(np.int8)
            packet[key+'_distance'] = a['distance_m'].astype(np.uint8)
            packet[key+'_direct'] = a['predictions'].astype(np.int8)
    np.savez_compressed(SAVE/'paths.npz',**packet)
    log['sha256'] = digest(SAVE/'paths.npz')
    write(SAVE/'paths.json',log)
    print('Label substitution and decisions identical in all nine runs.')


if __name__=='__main__':
    run()
