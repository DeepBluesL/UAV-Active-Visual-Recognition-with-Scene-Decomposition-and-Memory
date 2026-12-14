"""Source-only follow-up. Fit correction ratios without any evaluation scenes."""
import numpy as np
from threadpoolctl import threadpool_limits
from .. import fit
import torch
from ..fusion_fit import audit
from ..fusion_nested import nested_scores
from ..adaptive_fusion import PAPER as BASE, OUT as PREV, GRID, PENALTY, logistic
from .common import (OUT, PAPER, LABELS, MODELS, SEEDS, TEST, bands, cohort, indices, index_digest,
                     identity, visible, validate_pixels, read, require, sha, write)
from .five_way import VARIABLES, DESIGNS, mix, design
from .train import load_embeddings


def learn(target, predictions, verifier, sharpness):
    # Axes are source seed, training detail, view, class.
    dims = (len(predictions), len(verifier), len(target))
    p = np.broadcast_to(predictions[:, None], (*dims, 5)).reshape(-1, 5).astype(float)
    v = np.broadcast_to(verifier, (*dims, 5)).reshape(-1, 5).astype(float)
    q = np.broadcast_to(sharpness, dims).ravel()
    y = np.broadcast_to(target, dims).ravel()
    require(np.all(np.abs(p.sum(1)-1.) < 2.e-6) and np.isfinite(v).all()
            and np.isfinite(q).all(), 'Bad training rows')
    u = np.log(np.maximum(p, 1.e-12))
    different = p.argmax(1) != v.argmax(1)
    invariant = int(((p.argmax(1) == y) & ~different).sum())
    # Both branches choose the same label on the other rows at every ratio.
    a, b = u[different], v[different]
    grid = [int((mix(a, b, r).argmax(1) == y[different]).sum()) + invariant for r in GRID]
    best = float(GRID[np.argmax(grid)])
    keep = (p.argmax(1) == y) ^ (v.argmax(1) == y)
    x, offset = design(p[keep], u[keep], v[keep], q[keep])
    wins = (v[keep].argmax(1) == y[keep])
    models = {name: logistic(x[:, :n], wins, offset, np.ones(len(wins)))
              for name, n in DESIGNS.items()}
    return dict(n=len(y), different=int(different.sum()), informative=len(wins),
                wins=int(wins.sum()), grid_correct=grid, models=models,
                fixed=best if np.isfinite(best) else 'V')


def run():
    fit.configure()
    validate_pixels('boxes.npy')
    scenes, _ = cohort()
    eligible = visible()
    fits = read(OUT / 'fits.json')
    oof = read(BASE / 'fits.json')['oof']
    audit(oof)
    record = dict(inputs=identity('fit_five', 'five_way', 'train'), plan=sha(PAPER / 'EXTENSION.md'),
                  fits=sha(OUT / 'fits.json'), fields=list(VARIABLES), penalty=PENALTY, source='18',
                  grid=[float(w) if np.isfinite(w) else 'V' for w in GRID], models={})
    for name in MODELS:
        rows, x, sharp, log = load_embeddings(name, 'native')
        info = fits['models'][name + '_native']
        require(log == info['embedding'], 'Training features differ from the original fit')
        crop = torch.full((3, len(eligible), x.shape[-1]), float('nan'), device='cuda')
        crop[:, rows] = torch.tensor(x, device='cuda')
        for f in range(3):
            fold = f'all_train_x{f}'
            ids = indices(scenes, bands('x', f)[0])
            ids = ids[eligible[ids]]
            mask = np.isin(np.arange(len(eligible)), ids)
            support = info['support'][fold]
            require(not np.isin(ids // 605 + 1, TEST).any() and
                    index_digest(mask) == support['rows'], 'Non-training input')
            z, beta = nested_scores(crop, eligible, oof['folds'][fold]['splits'], f, 0)
            require(np.allclose(beta, support['nested'], rtol=0, atol=1.e-6),
                    'Calibration changed between experiments')
            probs = []
            for seed in SEEDS:
                key = f'all_train_18_x{f}_{seed}'
                path = PREV / (key + '.npz')
                require(sha(path) == oof['fits'][key]['sha256'], 'Upstream data changed')
                with np.load(path, allow_pickle=False) as file:
                    probs.append(file['prob'][ids])
            result = learn(LABELS[ids // 605], np.stack(probs), z[:, ids],
                           sharp[:, np.searchsorted(rows, ids)])
            result.update(rows=support['rows'], nested=beta)
            record['models'][f'{name}_x{f}'] = result
            print(name, f, result['n'], result['informative'], result['fixed'], flush=True)
        del crop
    write(OUT / 'five_fits.json', record)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
