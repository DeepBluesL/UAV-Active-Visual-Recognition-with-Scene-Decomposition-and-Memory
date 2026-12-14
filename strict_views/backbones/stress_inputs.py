"""Re-evaluate existing common-recipe targets with the same pixel operators as the verifier."""
import numpy as np
from .vision import classifier, fit, setup, torch
from .proposals import DIRECTORY, runs
from .common import (CACHE, OUT, PAPER, MODELS, TEST, TEST_LEVELS, bands, cohort, indices,
                     identity, index_digest, validate_pixels, visible, read, sha, write, require)
from ..rq4_fit import degrade


def training_scales(valid):
    """Only training crops contribute to the relative sharpness scale."""
    folder = OUT / 'embeddings/r50v2_native_train'
    train, _ = cohort()
    meta = read(OUT / 'fits.json')['models']['r50v2_native']
    for key in ('rows.npy', 'sharpness.npy'):
        require(sha(folder / key) == meta['embedding']['files'][key], 'Training quality changed')
    ids = np.load(folder / 'rows.npy')
    q = np.load(folder / 'sharpness.npy').astype(float)
    record = []
    for f in range(3):
        rows = indices(train, bands('x', f)[0])
        rows = rows[valid[rows]]
        take = np.searchsorted(ids, rows)
        scale = float(.5 * np.median(q[0, take] - q[1, take]))
        mask = np.isin(np.arange(len(valid)), rows)
        require(np.array_equal(ids[take], rows) and scale > 0 and
                index_digest(mask) == meta['support'][f'all_train_x{f}']['rows'], 'Scale rows changed')
        record.append(dict(b=scale, rows=index_digest(mask), n=len(rows)))
    return record


@torch.inference_mode()
def run():
    env = setup()
    validate_pixels('clean.npy', 'boxes.npy')
    manifest = read(OUT / 'manifest.json')
    require(all(sha(OUT / k) == manifest['files'][k] for k in ('proposals.npz', 'classifiers.json',
            'fits.json')), 'Historical inputs changed')
    data = read(OUT / 'classifiers.json')
    require(data['environment'] == env, 'Changed vision environment')
    valid = visible()
    record = dict(inputs=identity('stress_inputs', 'vision', 'proposals'), env=env,
                  plan=sha(PAPER / 'STRESS.md'), source=sha(OUT / 'manifest.json'),
                  scales=training_scales(valid), levels=list(TEST_LEVELS[1:]), error=0.)
    ids = indices(TEST, np.ones(605, bool))
    pixels = np.load(CACHE / 'clean.npy', mmap_mode='r')
    with np.load(OUT / 'proposals.npz', allow_pickle=False) as z:
        prior = z['prob']
    packet = np.full((len(TEST_LEVELS)-1, *prior.shape), np.nan, np.float32)
    packet[:, :, :, ~valid[ids]] = 0.
    for name, seed, f, key in runs():
        i, t = MODELS.index(name), seed - 42
        path = DIRECTORY / (key + '.pt')
        require(sha(path) == data['fits'][key]['sha256'], 'Different classifier state')
        net = classifier(name, seed)
        net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        net.eval()
        rows = np.flatnonzero(valid[ids] & bands('x', f)[1][ids % 605])
        for start in range(0, len(rows), fit.BATCH):
            ix = rows[start:start + fit.BATCH]
            batch = fit.minibatch(torch.from_numpy(pixels[ids[ix]]).cuda())
            clean = net(batch).softmax(1).cpu().numpy()
            gap = float(np.abs(clean - prior[i, t, ix]).max())
            record['error'] = max(gap, record['error'])
            require(gap < 1.e-6 and np.array_equal(clean.argmax(1), prior[i, t, ix].argmax(1)),
                    'Failed to reproduce clean proposals')
            for j, level in enumerate(TEST_LEVELS[1:]):
                packet[j, i, t, ix] = net(degrade(batch, level)).softmax(1).cpu().numpy()
        del net
        if f == 2:
            print(name, seed, 'clean control error', record['error'], flush=True)
    require(np.allclose(packet.sum(-1), valid[ids], atol=2.e-6) and (packet >= 0).all(),
            'Stress-test predictions are incomplete')
    path = OUT / 'stress_inputs.npz'
    np.savez_compressed(path, prob=packet)
    write(OUT / 'stress_inputs.json', dict(record, sha256=sha(path)))


if __name__ == '__main__':
    run()
