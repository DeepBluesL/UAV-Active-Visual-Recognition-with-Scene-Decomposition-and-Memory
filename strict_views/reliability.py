"""Training-free utilities and packet definition for the paired verification gate."""
import numpy as np

from .protocol import ROOT, LABELS, DOCS, read, partition, require, digest
from .conflicts import PAPER as PREVIOUS

PAPER = ROOT/'docs/reliable_gate'
OUT = ROOT/'output/reliable_gate'
REGIMES = ('all_train', 'omit_hatch_train')
METHODS = ('direct', 'sorted', 'swap_hp', 'swap_ss', 'precision', 'visual_only',
           'direct_visual', 'own_frame', 'projected', 'paired')
SEEDS = (42,43,44)


def cohort(omit):
    scenes, _, groups = partition(read(DOCS/'context_edges.json'))
    return scenes[LABELS[scenes-1] != 0] if omit else scenes, groups


def precision_prior(confusion):
    """Equalize the true class prior, then compute a smoothed precision logit."""
    count = np.asarray(confusion, float)
    support = count.sum(1) > 0
    normalized = count[support] / count[support].sum(1, keepdims=True)
    diagonal = np.diag(count)[support] / count[support].sum(1)
    smoothed = (diagonal + .05)/(normalized[:, support].sum(0) + .10)
    prior = np.zeros(5, float)
    prior[support] = np.log(smoothed/(1-smoothed))
    return prior


def sources():
    names = ('docs/reliable_gate/PLAN.md', 'docs/conflict_pairs/training.json',
             'docs/conflict_pairs/cross.json', 'docs/gate_transfer/fits.json',
             'strict_views/reliable_fit.py', 'strict_views/reliability.py')
    return {name:digest(ROOT/name) for name in names}


def verify_previous():
    require(digest(PREVIOUS/'cross.npz') == read(PREVIOUS/'cross.json')['sha256'],
            'Changed seed crossover')
