"""Freeze a resolution-augmented native head for every encoder before scoring any of them."""
import numpy as np
from .. import fit
import torch
from ..reliable_fit import fit_support
from .common import (OUT, PAPER, MODELS, TEST, TRAIN_LEVELS, TEST_LEVELS, cohort, indices, bands,
                     visible, validate_pixels, identity, sha, read, write, require, index_digest)
from .train import load_embeddings


def train():
    validate_pixels('boxes.npy')
    scenes, groups = cohort()
    valid = visible()
    ref = read(OUT / 'fits.json')
    log = dict(inputs=identity('resolution_fit', 'train'), fits=sha(OUT / 'fits.json'),
               plan=sha(PAPER / 'RESOLUTION.md'), levels=list(TRAIN_LEVELS), models={})
    heads = {}
    scale = 1. / np.sqrt(len(TRAIN_LEVELS))
    for name in MODELS:
        rows, x, _, record = load_embeddings(name, 'native')
        prior = ref['models'][name + '_native']
        require(record == prior['embedding'], 'Changed frozen feature cache')
        for f in range(3):
            subset = indices(scenes, bands('x', f)[0])
            ids = subset[valid[subset]]
            mask = np.isin(np.arange(len(valid)), ids)
            ix = np.searchsorted(rows, ids)
            original = prior['support'][f'all_train_x{f}']
            require(index_digest(mask) == original['rows'] and np.array_equal(rows[ix], ids)
                    and not np.isin(ids // 605 + 1, TEST).any(), 'Changed training rows')
            # Scaling the feature matrix makes three copies contribute one unit of mass.
            batch = torch.tensor(x[:, ix].reshape(-1, x.shape[-1]), device='cuda') * float(scale)
            state, info = fit_support(batch, np.tile(ids, len(TRAIN_LEVELS)), groups)
            require(info['groups'] == original['groups'] and info['classes'] == list(range(5)),
                    'Calibration groups or classes changed')
            key = f'{name}_x{f}'
            log['models'][key] = dict(info, n=len(ids), rows=original['rows'])
            heads[key + '_coef'] = (state['coef'] * float(scale)).numpy()
            heads[key + '_bias'] = state['bias'].numpy()
            del batch
        print('fitted three augmented heads', name, flush=True)
    path = OUT / 'resolution_heads.npz'
    np.savez_compressed(path, **heads)
    write(OUT / 'resolution_fits.json', dict(log, heads=sha(path)))


def score():
    fit_log = read(OUT / 'resolution_fits.json')
    require(len(fit_log['models']) == 12 and fit_log['heads'] == sha(OUT / 'resolution_heads.npz'),
            'Incomplete resolution run')
    visits = indices(TEST, np.ones(605, bool))
    valid = visible()[visits]
    scores = np.zeros((len(MODELS), len(TEST_LEVELS), len(visits), 5), dtype=np.float32)
    with np.load(OUT / 'resolution_heads.npz', allow_pickle=False) as heads:
        for i, name in enumerate(MODELS):
            rows, x, _, log = load_embeddings(name, 'native', test=True)
            require(np.array_equal(rows, visits[valid]) and
                    log == read(OUT / 'manifest.json')['held'][name]['native'], 'Changed held rows')
            for f in range(3):
                prefix = f'{name}_x{f}_'
                w, b = (torch.tensor(heads[prefix+k], device='cuda') for k in ('coef', 'bias'))
                ix = np.flatnonzero(bands('x', f)[1][rows % 605])
                out = torch.tensor(x[:, ix], device='cuda') @ w + b
                scores[i][:, np.flatnonzero(valid)[ix]] = out.cpu().numpy()
    require(np.isfinite(scores).all() and np.all((scores != 0).any(-1) == valid),
            'Incomplete resolution outputs')
    path = OUT / 'resolution_scores.npz'
    np.savez_compressed(path, scores=scores)
    write(OUT / 'resolution_scores.json', dict(sha256=sha(path), fits=sha(OUT / 'resolution_fits.json'),
           inputs=sha(OUT / 'manifest.json')))


if __name__ == '__main__':
    fit.configure()
    train()
    score()
