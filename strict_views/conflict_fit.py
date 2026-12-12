"""Reproduce gate controls and intervene on training rows without scoring tests."""
from .transfer import init, model, predict50
from .transfer_metrics import DOC, SAVE, TASKS
from .active import features, classify_region, FeatureGate
from .crossover import Sample, network, maxdiff
from .gate_targets import examples, optimize
from .prepare import CACHE
from .protocol import ROOT, OUT as STRICT, digest, read, write, require, bands
from .shadow import ids_for
from .conflicts import OUT, NAMES, changed_groups

import numpy as np
import torch


def reorder(x, joint):
    """Joint ordering keeps each class's old and new score in the same column."""
    a, b = x[:, 135:140], x[:, 275:280]
    if joint:
        secondary = b.argsort(descending=True, stable=True)
        primary = a.gather(1, secondary).argsort(descending=True, stable=True)
        order = secondary.gather(1, primary)
        u, v = a.gather(1, order), b.gather(1, order)
    else:
        u, v = a.sort(descending=True).values, b.sort(descending=True).values
    return torch.cat([x[:, :135], u, x[:, 140:275], v], 1)


class OrderedGate(FeatureGate):
    def __init__(self, state, joint):
        super().__init__(2)
        self.load_state_dict(state)
        self.joint = joint

    def forward(self, x):
        return super().forward(reorder(x, self.joint))


def identity():
    sources = ['strict_views/conflict_fit.py', 'strict_views/conflicts.py',
               'docs/conflict_pairs/PLAN.md', 'docs/gate_transfer/fits.json',
               'docs/gate_transfer/paths.json', 'active_evidence/experiment.py',
               'active_evidence/model.py', 'active_evidence/ablation_model.py']
    return {name: digest(ROOT/name) for name in sources}


def train():
    scenes, ref, info = init()
    logs = read(DOC/'fits.json')['fits']
    boxes = np.load(CACHE/'boxes.npy')[0]
    pixels = np.load(CACHE/'clean.npy', mmap_mode='r')
    visible = boxes.reshape(-1, 4).any(1)
    obs, hashes = features(scenes.tolist(), boxes)
    require(hashes == read(SAVE/'train_features.json'), 'Training observations changed')
    manifest = {'source': identity(), 'gates': list(NAMES), 'fits': {}}
    for seed, f in TASKS:
        key = f'x{f}_{seed}'
        folder = SAVE/key
        record = logs[key]
        upstream = STRICT/'runs'/key/'upstream.pt'
        require(record['identity']['source'] == info and
                digest(SAVE/'train_features.json') == record['identity']['features'] and
                digest(upstream) == ref['identity']['upstream'][key] and
                all(digest(folder/k) == sha for k, sha in record['files'].items()), 'Source mismatch')
        allowed, held = bands('x', f)
        rows = ids_for(scenes, allowed)
        require(not held[rows%605].any(), 'Training includes held views')
        p18 = torch.full((150*605, 5), float('nan'), device='cuda')
        p18[rows] = classify_region(upstream, pixels, rows, visible)
        p50 = predict50(model(seed, folder/'r50.pt'), pixels, rows, visible)
        packs = [examples(Sample(scenes, obs, p, [allowed], seed), seed) for p in (p18, p50)]
        ((a, ya), rng), ((b, yb), other) = packs
        require(torch.equal(rng, other) and torch.equal(a[:, :135], b[:, :135])
                and torch.equal(a[:, 140:275], b[:, 140:275])
                and torch.isfinite(a).all() and torch.isfinite(b).all(), 'Unpaired histories')
        old = torch.load(folder/'gates.pt', map_location='cpu', weights_only=True)
        nets = [optimize(x, y, seed, rng) for x in (a, b) for y in (ya, yb)]
        err = max(maxdiff(net, network(state)) for net, state in zip(nets, old))
        require(err == 0, 'Original gate did not reproduce')
        masks, row = changed_groups(b.cpu().numpy(), ya.cpu().numpy(), yb.cpu().numpy(),
                                   20261212 + seed*10 + f)
        require(row['changed'] == record['targets_changed'] and row['rows'] == record['target_rows'],
                'Supervision counts changed')
        for mask in masks:
            y = torch.where(torch.as_tensor(mask, device='cuda')[:, None], yb, ya)
            nets.append(optimize(b, y, seed, rng))
        for joint in (True, False):
            for x, y in ((a, ya), (b, yb)):
                nets.append(optimize(reorder(x, joint), y, seed, rng))
        require(len(nets) == len(NAMES), 'Wrong training cells')
        file = OUT/key/'gates.pt'
        file.parent.mkdir(parents=True, exist_ok=True)
        torch.save([g.state_dict() for g in nets], file)
        row.update({'sha256': digest(file), 'max_control_error': err})
        manifest['fits'][key] = row
        print(key, row['changed_conflicts'], '/', row['changed'], 'changed rows in conflicts', flush=True)
    write(OUT/'training.json', manifest)


if __name__ == '__main__':
    train()
