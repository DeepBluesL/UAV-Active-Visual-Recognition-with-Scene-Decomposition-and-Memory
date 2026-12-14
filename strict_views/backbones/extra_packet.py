"""Attach source-gate responses to the two additional target training recipes."""
import numpy as np
from .. import fit
import torch
from ..rq4 import PAPER as RQ4
from .common import OUT, PAPER, MODELS, read, write, sha, require, validate_pixels
from .packet import new_gates

EXTRA = OUT/'optimization'


@torch.inference_mode()
def run():
    fit.configure()
    validate_pixels('boxes.npy')
    log = read(EXTRA/'predictions.json')
    require(log['training']==sha(EXTRA/'training.json') and
            read(EXTRA/'training.json')['origin']['plan']==sha(PAPER/'OPTIMIZATION.md'),
            'Supplementary training manifest changed')
    with np.load(RQ4/'evidence.npz',allow_pickle=False) as z:
        original = [z[f'g{t}'] for t in range(3)]
    record = dict(files={},max_error=0.)
    for key in ('split_lr','linear'):
        path = EXTRA/(key+'.npz')
        require(sha(path)==log[key],'Changed probabilities')
        with np.load(path,allow_pickle=False) as z:
            target = z['prob']
        if key=='linear':
            target = np.repeat(target,3,axis=1)
        require(target.shape[:2]==(len(MODELS),3),'Target order')
        scores,gap = new_gates(target,original)
        record['max_error'] = max(record['max_error'],gap)
        np.savez_compressed(EXTRA/(key+'_gates.npz'),**scores)
        print(key,'max gate control deviation',gap,flush=True)
    for k in ('training.json','predictions.json','isolated.npz','split_lr.npz','linear.npz',
              'split_lr_gates.npz','linear_gates.npz'):
        record['files'][k] = sha(EXTRA/k)
    write(EXTRA/'manifest.json',record)


if __name__=='__main__':
    run()
