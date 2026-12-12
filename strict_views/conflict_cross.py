"""Full source-by-target seed crossover, with each target's paths kept fixed."""
from pathlib import Path

from .conflict_replay import gates_for
from .conflict_fit import identity
from .active import CACHE, configure, features
from .crossover import trace
from .conflicts import STARTS, OUT, PAPER, NAMES, POLICIES, reference
from .protocol import ROOT, TEST, digest, read, write, require, bands
from .transfer_metrics import SAVE, DOC
import numpy as np
import torch


@torch.inference_mode()
def run():
    configure()
    manifest = read(OUT/'training.json')
    require(manifest['source'] == identity() and manifest['gates'] == list(NAMES)
            and digest(OUT/'actions.npz') == read(OUT/'replay.json')['sha256'], 'Base experiment changed')
    require(digest(CACHE/'boxes.npy') == read(ROOT/'docs/strict_views/fits.json')['inputs']['pixels']['boxes.npy'],
            'Changed boxes')
    obs, hashes = features(TEST.tolist(), np.load(CACHE/'boxes.npy')[0])
    require(hashes == read(SAVE/'test_features.json') and
            digest(SAVE/'test_features.json') == read(DOC/'fits.json')['test_features'], 'Changed features')
    history, scores, _ = reference()
    with np.load(OUT/'actions.npz') as z:
        original = z['ops']
    # Policy, target classifier, source classifier, readout, source seed, target seed, row, step.
    actions = np.full((3, 2, 2, 3, 3, 3, len(STARTS), 5), -2, np.int8)
    for f in range(3):
        mask = bands('x', f)[1][STARTS%605]
        ids = STARTS[mask]
        for source_seed in range(3):
            key = f'x{f}_{42+source_seed}'
            gates = gates_for(key, manifest)
            for target_seed in range(3):
                for j, table in enumerate(scores):
                    p = torch.full((150*605, 5), float('nan'), device='cuda')
                    p[ids] = torch.as_tensor(table[target_seed, mask], device='cuda')
                    for k, h in enumerate(history):
                        local = h[target_seed, mask]
                        for source in range(2):
                            arch = '50' if source else '18'
                            names = [arch+'_'+arch, 'joint'+arch, 'sort'+arch]
                            cells = [NAMES.index(name) for name in names]
                            ops = np.stack([trace(gates[g], obs, p, local) for g in cells])
                            if target_seed == source_seed:
                                require(np.array_equal(ops, original[k, j, cells, target_seed][:, mask]),
                                        'Same-seed reproduction failed')
                            actions[k, j, source, :, source_seed, target_seed][:, mask] = ops
            print(key, 'source complete', flush=True)
    require(np.isin(actions, [-1, 0, 1]).all(), 'Incomplete seed pairs')
    file = OUT/'cross.npz'
    np.savez_compressed(file, ops=actions)
    write(OUT/'cross.json', {'sha256': digest(file), 'code': digest(Path(__file__)),
          'source': digest(OUT/'actions.npz'), 'training': digest(OUT/'training.json'),
          'plan': digest(PAPER/'TRANSFER.md'), 'policies': list(POLICIES),
          'readout': ['original', 'joint', 'sort'], 'diagonal_verified': True})


if __name__ == '__main__':
    run()
