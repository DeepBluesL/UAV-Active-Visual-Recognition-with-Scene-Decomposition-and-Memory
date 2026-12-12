"""Independent checks and readouts for complete active-view repeats."""
import numpy as np

from .protocol import GRID


def verify(history, choices, distance, p, axis, scenes):
    h, c = np.asarray(history), np.asarray(choices)
    d, p, scenes = np.asarray(distance), np.asarray(p), np.asarray(scenes)
    n = len(scenes) * 605
    if (axis not in ('x', 'y') or scenes.ndim != 1 or not len(scenes)
            or not np.all(np.diff(scenes) > 0) or np.any((scenes<1)|(scenes>150))
            or any(x.dtype.kind not in 'iu' for x in (scenes,h,c))):
        raise ValueError('axis/scenes invalid')
    if h.shape != (n, 6) or c.shape != (n, 5) or d.shape != (n,) or p.shape != (n, 5):
        raise ValueError('walk shapes invalid')
    mass = p.sum(1)
    if (not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
            or not np.all((mass==0) | (np.abs(mass-1) < 1e-5))):
        raise ValueError('invalid probabilities')
    ids = (scenes[:, None] - 1) * 605 + np.arange(605)[None, :]
    flat = ids.ravel()
    if not np.array_equal(h[:, 0], flat):
        raise ValueError('starts must cover each test view in scene order')
    if not np.isfinite(d).all() or (d < 0).any() or (d > 40 + 1e-6).any():
        raise ValueError('invalid total distance')
    pred = np.full((n, 7), -1, np.int8)
    conflict = np.zeros(n, bool)
    bounds = np.array_split(np.arange(11), 3)
    axis_col = 0 if axis == 'x' else 1
    band = np.empty(11, int)
    for k, b in enumerate(bounds):
        band[b] = k
    lookup = {int(v): i for i, v in enumerate(flat)}
    for i, row in enumerate(h):
        valid = np.flatnonzero(row >= 0)
        if len(valid) == 0 or valid[0] != 0 or not np.array_equal(valid, np.arange(len(valid))):
            raise ValueError('history must start at column 0 and use trailing padding')
        if (row[len(valid):] != -1).any() or (c[i, len(valid)-1:] != -1).any():
            raise ValueError('padding/action mismatch')
        views = row[:len(valid)].astype(int)
        if any(v not in lookup for v in views):
            raise ValueError('history view outside supplied scenes')
        si = (views // 605)
        if np.any(si != views[0] // 605):
            raise ValueError('scene changed')
        gi = views % 605
        coords = GRID[gi]
        b = band[(coords[:, axis_col] + 50) // 10]
        if np.any(b != b[0]):
            raise ValueError('crossed fold band')
        labels, probs = [], []
        for v in views:
            q = p[lookup[int(v)]]
            if q.sum() == 0:
                labels.append(-1); probs.append(0.)
            else:
                labels.append(int(np.argmax(q))); probs.append(float(q.max()))
        # Validate moves, actions and per-step forced overrides.
        for t in range(1, len(views)):
            delta = coords[t].astype(int) - coords[t-1].astype(int)
            dist = float(np.linalg.norm(delta))
            if dist <= 0 or dist > 40 + 1e-6 or np.count_nonzero(delta) != 1 or dist % 10:
                raise ValueError('illegal uniaxial movement')
            if c[i, t-1] not in (0, 1):
                raise ValueError('invalid action')
            force_retain = labels[t] < 0 or views[t] in views[:t]
            if force_retain and c[i, t-1] != 1:
                raise ValueError('repeat/missing evidence must retain')
            if not force_retain and not any(x >= 0 for x in labels[:t]) and c[i, t-1] != 0:
                raise ValueError('first valid evidence must replace')
        if abs(sum(np.linalg.norm(coords[t].astype(float)-coords[t-1].astype(float)) for t in range(1,len(views))) - d[i]) > 1e-4:
            raise ValueError('distance total mismatch')
        novel = []
        memory = labels[0]
        pickup_memory = labels[0]
        picked = labels[0]
        best, total, count = -1., np.zeros(5, np.float32), 0
        seen = set()
        for t, (lab, conf, v) in enumerate(zip(labels, probs, views)):
            if lab >= 0:
                is_novel = int(v) not in seen
                if is_novel:
                    novel.append(lab)
                    if not (lab == 1 and pickup_memory >= 0 and pickup_memory != 1):
                        picked = lab
                        pickup_memory = lab
                if conf > best: best, maximum = conf, lab
                if int(v) not in seen:
                    total += p[lookup[int(v)]].astype(np.float32); count += 1; seen.add(int(v))
            if t and c[i,t-1] == 0 and lab >= 0: memory = lab
        start = labels[0]
        final = labels[-1]
        latest = novel[-1] if novel else -1
        mean = int(np.argmax(total / np.float32(count))) if count else -1
        gate = memory
        pred[i] = (start, final, latest, picked, maximum if best >= 0 else -1, mean, gate)
        vis = [x for x in labels if x >= 0]
        conflict[i] = len(set(vis)) >= 2
    return pred, conflict
