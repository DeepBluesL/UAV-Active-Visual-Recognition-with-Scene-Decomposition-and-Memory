"""Adaptive ratios for five-class scores. Inference needs no truth or episode metadata."""
import numpy as np
from ..adaptive_fusion import fixed_weight, multiplier
from .common import require

VARIABLES = ('upstream_margin', 'verifier_margin', 'upstream_entropy', 'verifier_entropy',
             'js_divergence', 'sharpness')
DESIGNS = dict(intercept=0, strengths=4, disagreement=5, quality=6)


def distribution(z):
    z = np.asarray(z, dtype=float)
    p = np.exp(z - z.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def entropy(p):
    return -(p * np.log(np.maximum(p, 1.e-30))).sum(1)


def margin(x):
    top = np.partition(x, -2, axis=1)[:, -2:]
    return np.log1p(top[:, 1] - top[:, 0])


def design(p, u, v, q):
    """Offset is the log margin ratio on the two opposing top labels."""
    i = np.arange(len(p))
    a, b = p.argmax(1), v.argmax(1)
    g = u[i, a] - u[i, b]
    d = v[i, b] - v[i, a]
    offset = np.log(np.maximum(d, 1.e-10)) - np.log(np.maximum(g, 1.e-10))
    soft = distribution(v)
    hp, hv = entropy(p), entropy(soft)
    js = entropy(.5 * (p + soft)) - .5 * (hp + hv)
    x = np.column_stack((margin(u), margin(v), hp, hv, js, q))
    require(np.isfinite(x).all() and np.isfinite(offset).all(), 'Invalid fusion input')
    return x, offset


def mix(u, v, ratio):
    """A convex blend avoids changing a view's scale just because its ratio is large."""
    w = 1. / (1. + np.asarray(ratio))
    return w[..., None] * u + (1. - w[..., None]) * v


def fuse(p, v, sharpness, record):
    """Return per-view five-way score vectors, including all comparison rules."""
    p, v, q = (np.asarray(a, dtype=float) for a in (p, v, sharpness))
    require(p.ndim == 2 and p.shape == v.shape == (len(q), 5) and q.ndim == 1
            and np.isfinite(v).all() and np.isfinite(q).all() and (p >= 0).all()
            and np.all(np.abs(p.sum(1) - 1.) < 2.e-6), 'Invalid five-way evidence')
    u = np.log(np.maximum(p, 1.e-12))
    out = dict(log_upstream=u, open=v, equal=(u+v) * .5, fixed=mix(u, v, fixed_weight(record)))
    use = p.argmax(1) != v.argmax(1)
    x, _ = design(p[use], u[use], v[use], q[use])
    for name in DESIGNS:
        z = out['equal'].copy()
        z[use] = mix(u[use], v[use], multiplier(record['models'][name], x))
        out[name] = z
    return out
