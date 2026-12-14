"""Optional image-to-score spot checks on the source caches. No fit is performed."""
import argparse
import numpy as np
from .common import (CACHE, OUT, PAPER, MODELS, SCALES, TEST, TEST_LEVELS, bands, checkpoint,
                     indices, read, require, sha, side, validate_pixels, visible, write)
from .vision import torch, F, fit
from .inference import CommonProposer, CropVerifier


def reference_cls(rgb, scale):
    """Independent ViT-S/14 evaluation from Meta's checkpoint using explicit attention."""
    state = torch.load(checkpoint('dino'), map_location='cuda', weights_only=True)

    def norm(x, key):
        return F.layer_norm(x, (384,), state[key + '.weight'], state[key + '.bias'], eps=1.e-6)

    def linear(x, key):
        return F.linear(x, state[key + '.weight'], state[key + '.bias'])

    n = len(rgb)
    size = side('dino', scale)
    x = F.interpolate(rgb, size=(size, size), mode='bicubic', align_corners=False)
    y = F.conv2d(x, state['patch_embed.proj.weight'], state['patch_embed.proj.bias'], stride=14)
    x = torch.cat([state['cls_token'].expand(n, -1, -1), y.flatten(2).transpose(1, 2)], dim=1)
    pos = state['pos_embed']
    patch = pos[:, 1:].reshape(1, 37, 37, -1).permute(0, 3, 1, 2)
    patch = F.interpolate(patch, scale_factor=(size // 14 + .1) / 37, mode='bicubic',
                          align_corners=False, antialias=False)
    x = x + torch.cat([pos[:, :1], patch.flatten(2).transpose(1, 2)], dim=1)
    for i in range(12):
        key = f'blocks.{i}.'
        qkv = linear(norm(x, key + 'norm1'), key + 'attn.qkv')
        q, k, v = qkv.reshape(n, x.shape[1], 3, 6, 64).permute(2, 0, 3, 1, 4)
        weights = ((q / 8.) @ k.transpose(-2, -1)).softmax(-1)
        y = (weights @ v).transpose(1, 2).reshape_as(x)
        x = x + linear(y, key + 'attn.proj') * state[key + 'ls1.gamma']
        u = F.gelu(linear(norm(x, key + 'norm2'), key + 'mlp.fc1'))
        x = x + linear(u, key + 'mlp.fc2') * state[key + 'ls2.gamma']
    return F.normalize(norm(x, 'norm')[:, 0], dim=1)


@torch.inference_mode()
def run(local):
    folder = OUT if local else PAPER
    validate_pixels('clean.npy', 'boxes.npy')
    valid = visible()
    rows = indices(TEST, np.ones(605, bool))
    pixels = np.load(CACHE / 'clean.npy', mmap_mode='r')
    log = {}
    with np.load(folder / 'resolution_scores.npz', allow_pickle=False) as data:
        additional = data['scores']
    for name in MODELS:
        path = folder / (name + '.npz')
        require(sha(path) == read(folder / 'manifest.json')['files'][path.name], 'Bad scores')
        with np.load(path, allow_pickle=False) as data:
            scores = data['scores']
        for i, scale in enumerate((*SCALES, 'native')):
            augmented = i == len(SCALES)
            gap = 0.
            cls = 0.
            n = 0
            for f in range(3):
                good = np.flatnonzero(bands('x', f)[1][rows % 605] & valid[rows])
                pick = good[np.linspace(0, len(good) - 1, 8, dtype=int)]
                views = rows[pick] % 605
                net = CropVerifier(name, views[0], scale, folder, augmented)
                require(f == net.fold, 'Incorrect inference band')
                rgb = pixels[rows[pick]]
                for j, level in enumerate(TEST_LEVELS):
                    predicted = net.score(rgb, views, level)
                    expected = (additional[MODELS.index(name), j, pick] if augmented
                                else scores[i, 0, j, pick])
                    require(np.array_equal(predicted.argmax(1), expected.argmax(1)),
                            'Archived decisions differ from streaming inference')
                    gap = max(gap, float(np.abs(predicted - expected).max()))
                    n += len(pick)
                if name == 'dino' and not augmented:
                    x = fit.minibatch(torch.tensor(rgb, device='cuda'))
                    d = reference_cls(x, scale) - F.normalize(net.net(x), dim=1)
                    cls = max(cls, float(d.abs().max()))
                del net
            require(gap < .001 and cls < .0001, 'Image or representation mismatch')
            entry = dict(decisions=n, max_logit_error=gap)
            if name == 'dino' and not augmented:
                entry.update(max_normalized_cls_error=cls, reference_crops=24)
            key = name + ('_augmented' if augmented else '_' + scale)
            log[key] = entry
            print(key, entry, flush=True)
    if local:
        with np.load(folder / 'proposals.npz', allow_pickle=False) as data:
            original = data['prob']
        with np.load(folder / 'stress_inputs.npz', allow_pickle=False) as data:
            degraded = data['prob']
        gap = 0.
        n = 0
        for i, name in enumerate(MODELS):
            for f in range(3):
                good = np.flatnonzero(bands('x', f)[1][rows % 605] & valid[rows])
                pick = good[np.linspace(0, len(good) - 1, 8, dtype=int)]
                views = rows[pick] % 605
                net = CommonProposer(name, 42+f, views[0])
                for j, level in enumerate(TEST_LEVELS):
                    pred = net.predict(pixels[rows[pick]], views, level)
                    ref = (original if j == 0 else degraded[j-1])[i, f, pick]
                    gap = max(gap, float(np.abs(pred - ref).max()))
                    require(np.array_equal(pred.argmax(1), ref.argmax(1)), 'Upstream top-1 mismatch')
                    n += len(pick)
                del net
        require(gap < .0001, 'Upstream probabilities changed')
        log['upstream'] = dict(decisions=n, max_probability_error=gap)
        print('upstream', log['upstream'], flush=True)
        write(OUT / 'crop_audit.json', log)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local', action='store_true')
    run(parser.parse_args().local)
