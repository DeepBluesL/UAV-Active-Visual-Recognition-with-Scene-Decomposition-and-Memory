"""Replay new readouts and perturb only score indices on fixed conflict pairs."""
from .conflict_fit import identity, OrderedGate, reorder
from .active import features, configure, CACHE
from .crossover import network, trace
from .conflicts import STARTS, OUT, NAMES, PERM, POLICIES, reference, same_distance, events, memory_at
from .protocol import ROOT, TEST, digest, read, write, require, bands
from .transfer_metrics import DOC, SAVE, TASKS
from active_evidence.model import gate_input
from pathlib import Path

import numpy as np
import torch


def gates_for(key, training):
    file = OUT/key/'gates.pt'
    require(digest(file) == training['fits'][key]['sha256'], 'Gate weights changed')
    states = torch.load(file, map_location='cpu', weights_only=True)
    require(len(states) == len(NAMES), 'Missing training condition')
    return [OrderedGate(s, name.startswith('joint')).cuda().eval()
            if name.startswith(('joint', 'sort')) else network(s)
            for name, s in zip(NAMES, states)]


def channel_probe(nets, x):
    """Return every decision, in lexicographic order of new-to-original indices."""
    perm = torch.as_tensor(PERM, device=x.device)
    output = []
    for block in x.split(384):
        a, b = block[:, 135:140], block[:, 275:280]
        z = block[:, None, :].expand(-1, len(perm), -1).clone()
        z[:, :, 135:140] = a[:, perm]
        z[:, :, 275:280] = b[:, perm]
        z = z.flatten(0, 1)
        # Verify the canonical ordering even when there are ties.
        for joint in (True, False):
            frozen = reorder(block, joint)
            require(torch.equal(reorder(z, joint).view(len(block), len(perm), -1),
                                frozen[:, None].expand(-1, len(perm), -1)), 'Channel dependence')
        output.append(torch.stack([g(z).argmax(1).view(len(block), -1) for g in nets[:4]]))
    return np.packbits(torch.cat(output, 1).cpu().numpy().astype(np.uint8), axis=2)


def batch_checks(nets, h, actions, t, old, anchors, x, obs, p, run, policy, j):
    """Check both observed margins for any batch-dependent argmax on identical inputs."""
    records = []
    idx = np.flatnonzero(t > 0)
    for cell, gate in enumerate(nets):
        mem = memory_at(h, actions[cell], t)
        natural = actions[cell, idx, t[idx]-1]
        bad = (old == mem[idx]) & (anchors[cell] != natural)
        for pos in np.flatnonzero(bad):
            row = idx[pos]
            step = t[row]
            active = np.flatnonzero(h[:,step] >= 0)
            before = memory_at(h, actions[cell], np.full(len(h), step))
            u, v = before[active], h[active, step]
            full = gate_input(obs[u], p[u], obs[v], p[v])
            loc = np.searchsorted(active, row)
            require(torch.equal(full[loc], x[pos]), 'Different observations at shared anchor')
            pred = torch.stack([gate(full)[loc], gate(x)[pos]])
            margins = (pred[:, 0]-pred[:, 1]).tolist()
            require(pred.argmax(1).tolist() == [int(natural[pos]), int(anchors[cell, pos])]
                    and max(map(abs, margins)) < 1e-5, 'Unexplained batch discrepancy')
            records.append({'run': run, 'policy': policy, 'test': j, 'gate': cell,
                            'start': int(h[row,0]), 'step': int(step), 'margins': margins})
    return records


@torch.inference_mode()
def replay():
    configure()
    training = read(OUT/'training.json')
    require(training['source'] == identity() and training['gates'] == list(NAMES) and
            len(training['fits']) == len(TASKS), 'Training manifest changed')
    require(digest(CACHE/'boxes.npy') == read(ROOT/'docs/strict_views/fits.json')['inputs']['pixels']['boxes.npy'],
            'Test boxes changed')
    obs, hashes = features(TEST.tolist(), np.load(CACHE/'boxes.npy')[0])
    require(hashes == read(SAVE/'test_features.json') and
            digest(SAVE/'test_features.json') == read(DOC/'fits.json')['test_features'],
            'Test features changed')
    histories, scores, controls = reference()
    si, ri, alt = same_distance(histories[0], scores[0].sum(-1)>0)
    packet = {'alt_rows': np.stack((si, ri, alt)).astype(np.int32),
              'alternative': np.full((2, len(si)), -2, np.int8)}
    ops = np.full((3, 2, len(NAMES), 3, len(STARTS), 5), -2, np.int8)
    event_ids, checks = {}, []
    for policy, h in enumerate(histories):
        for j, p in enumerate(scores):
            key = f'{policy}_{j}'
            first, step, _, _ = events(h, p)
            seed, row = np.where(step > 0)
            old = h[seed, row, first[seed, row]]
            new = h[seed, row, step[seed, row]]
            event_ids[key] = (seed, row, old, new, step)
            packet[key+'_probe'] = np.zeros((4, len(row), 15), np.uint8)
            packet[key+'_anchor'] = np.full((len(NAMES), len(row)), -2, np.int8)
    for seed, f in TASKS:
        run = f'x{f}_{seed}'
        nets = gates_for(run, training)
        held = bands('x', f)[1]
        mask = held[STARTS%605]
        ids = STARTS[mask]
        i = seed-42
        for j, table in enumerate(scores):
            p = torch.full((150*605, 5), float('nan'), device='cuda')
            p[ids] = torch.as_tensor(table[i, mask], device='cuda')
            for policy, h in enumerate(histories):
                local = h[i, mask]
                require(np.all((local < 0) | held[local%605]), 'Crossed band')
                actions = np.stack([trace(g, obs, p, local) for g in nets])
                ops[policy, j, :, i][:, mask] = actions
                if policy == 1:
                    require(np.array_equal(actions[3*j], controls[policy][j, i, mask]),
                            'Controller 50 mismatch')
                else:
                    require(np.array_equal(actions[:4], controls[policy][j, :, i][:, mask]),
                            'Crossed decision control failed')
                key = f'{policy}_{j}'
                s, r, a, b, step = event_ids[key]
                include = (s == i) & mask[r]
                u, v = a[include], b[include]
                x = gate_input(obs[u], p[u], obs[v], p[v])
                require(torch.isfinite(x).all(), 'Anchor input outside test band')
                anchored = torch.stack([g(x).argmax(1) for g in nets]).cpu().numpy()
                checks.extend(batch_checks(nets, local, actions, step[i, mask], u, anchored, x,
                                           obs, p, run, policy, j))
                packed = channel_probe(nets, x)
                require(np.array_equal(packed[:, :, 0] >> 7, anchored[:4]), 'Probe identity failed')
                packet[key+'_anchor'][:, include] = anchored
                packet[key+'_probe'][:, include] = packed
            include = (si == i) & mask[ri]
            u, v = STARTS[ri[include]], alt[include]
            x = gate_input(obs[u], p[u], obs[v], p[v])
            require(torch.isfinite(x).all(), 'Alternative outside test band')
            packet['alternative'][j, include] = nets[3*j](x).argmax(1).cpu().numpy()
        print(run, 'paired actions verified', flush=True)
    packet['ops'] = ops
    file = OUT/'actions.npz'
    np.savez_compressed(file, **packet)
    write(OUT/'replay.json', {'sha256': digest(file), 'script': digest(Path(__file__)),
          'training': digest(OUT/'training.json'), 'policy_order': list(POLICIES),
          'reference': {k:digest(DOC/k) for k in ('decisions.npz','paths.npz')},
          'batch_discrepancies': checks, 'original_decisions_equal': True, 'canonical_inputs_invariant': True})


if __name__ == '__main__':
    replay()
