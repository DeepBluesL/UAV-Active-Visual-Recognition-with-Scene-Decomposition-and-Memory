"""Load frozen five-label crop verifiers from the score archive and original checkpoints."""
import numpy as np

from .common import (CHECKPOINTS, MODELS, SCALES, SEEDS, TEST_LEVELS, PAPER, OUT,
                     bands, read, require, sha)
from .readout import view_index


def fold_for(view):
    """The test stripe depends on geometry alone. No scene identifier is required."""
    index = view_index(view)
    return next(f for f in range(3) if bands('x', f)[1][index])


def load_head(folder, name, scale, fold, augmented=False):
    require(name in MODELS and scale in SCALES and fold in range(3), 'Unknown model or fold')
    record = read(folder / 'manifest.json')
    for key in ('fits.json', 'heads.npz'):
        require(sha(folder / key) == record['files'][key], 'Unverified head archive')
    fits = read(folder / 'fits.json')
    key = f'{name}_{scale}'
    spec = fits['models'][key]['embedding']['signature']
    require(spec['weights'] == CHECKPOINTS[name][1] and spec['name'] == name
            and fits['heads'] == record['files']['heads.npz'], 'Mismatched encoder and head')
    path = folder / 'heads.npz'
    prefix = f'{key}_all_train_x{fold}'
    if augmented:
        require(scale == 'native', 'Resolution augmentation was trained at the native budget')
        extra = read(folder / 'resolution_fits.json')
        prefix = f'{name}_x{fold}'
        path = folder / 'resolution_heads.npz'
        require(extra['fits'] == record['files']['fits.json'] and sha(path) == extra['heads']
                and extra['models'][prefix]['rows'] ==
                fits['models'][key]['support'][f'all_train_x{fold}']['rows'],
                'Unverified augmented head')
    with np.load(path, allow_pickle=False) as z:
        coef, bias = (z[f'{prefix}_{tag}'] for tag in ('coef', 'bias'))
    require(coef.shape == (CHECKPOINTS[name][2], 5) and bias.size == 5
            and np.isfinite(coef).all() and np.isfinite(bias).all(), 'Invalid head')
    return coef, bias


class _CropModel:
    def __init__(self, first_view):
        from .vision import setup
        setup()
        self.fold = fold_for(first_view)
        self._held = bands('x', self.fold)[1]

    def _encode(self, crops, views, level):
        from .vision import fit, torch
        from ..rq4_fit import degrade
        rgb = np.asarray(crops)
        require(level in TEST_LEVELS and len(views) > 0 and rgb.dtype == np.uint8
                and rgb.shape == (len(views), 128, 128, 3), 'Invalid RGB input or level')
        require(all(self._held[view_index(v)] for v in views), 'This episode crossed a held band')
        batch = fit.minibatch(torch.tensor(rgb, device='cuda'))
        return self.net(degrade(batch, level))


class CropVerifier(_CropModel):
    """Score already cropped RGB inputs in one buffered X band. Requires the CUDA environment."""

    def __init__(self, name, first_view, scale='native', folder=PAPER, augmented=False):
        super().__init__(first_view)
        from .vision import encoder, torch
        self.coef, self.bias = (torch.as_tensor(x, device='cuda')
                                for x in load_head(folder, name, scale, self.fold, augmented))
        self.net = encoder(name, scale)

    def score(self, crops, views, level=128):
        """Input uint8 [batch, 128, 128, 3]. Returns calibrated [batch, 5] logits."""
        from .vision import torch, F
        with torch.inference_mode():
            x = F.normalize(self._encode(crops, views, level), dim=1)
            return (x @ self.coef + self.bias).cpu().numpy()


class CommonProposer(_CropModel):
    """Load a locally trained eight-epoch classifier from the common-recipe arm."""

    def __init__(self, name, seed, first_view, folder=OUT):
        super().__init__(first_view)
        from .vision import classifier, torch
        require(name in MODELS and seed in SEEDS, 'Unknown classifier or training seed')
        key = f'{name}_x{self.fold}_{seed}'
        path = folder / 'classifiers' / (key + '.pt')
        record = read(folder / 'classifiers.json')['fits'][key]
        require(sha(path) == record['sha256'], 'Unverified upstream classifier')
        self.net = classifier(name, seed)
        self.net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        self.net.eval()

    def predict(self, crops, views, level=128):
        from .vision import torch
        with torch.inference_mode():
            return self._encode(crops, views, level).softmax(1).cpu().numpy()
