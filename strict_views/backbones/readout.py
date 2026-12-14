"""Online, label-free accumulation on a single UEVAVD trajectory. NumPy only."""
import numpy as np

from .common import require


def view_index(view):
    """Use the local grid index. Scene IDs would encode the true class."""
    require(isinstance(view, (int, np.integer)) and not isinstance(view, bool)
            and 0 <= view < 605, 'Expected a local zero-based view index from 0 to 604')
    return int(view)


class ViewReadout:
    """Create one instance per episode. Submit each distinct visible crop once.

    Pass five *calibrated logits*, in the project's class order. An upstream
    five-way probability vector is optional. Proposal-dependent decoders are
    available only if every visible visit supplied such a vector.
    """

    def __init__(self):
        self._seen = set()
        self._support = np.zeros(5, dtype=bool)
        self._logits = np.zeros(5)
        self._logp = np.zeros(5)
        self._prob = np.zeros(5)
        self._complete = True
        self._latest = -1

    @property
    def count(self):
        return len(self._seen)

    def observe(self, view, logits=None, upstream=None):
        """Return True if this observation was added. Omit both arrays for an invisible view."""
        view = view_index(view)
        if view in self._seen:
            return False
        if logits is None:
            require(upstream is None, 'Cannot use a proposal without verifier evidence')
            return False
        z = np.asarray(logits, dtype=np.float64)
        require(z.shape == (5,) and np.isfinite(z).all(), 'Expected five finite verifier logits')
        if upstream is not None:
            p = np.asarray(upstream, dtype=np.float64)
            require(p.shape == (5,) and np.isfinite(p).all() and (p >= 0).all()
                    and abs(p.sum() - 1) <= 2.e-6, 'Invalid proposal probabilities')
            self._support[p.argmax()] = True
            self._prob += p
            self._logp += np.log(np.maximum(p, 1.e-12))
        else:
            self._complete = False
        self._seen.add(view)
        self._logits += z
        self._latest = int(z.argmax())
        return True

    def decide(self):
        """Return class indices. The sentinel -1 indicates unavailable evidence."""
        ready = self.count and self._complete
        return dict(
            open=int(self._logits.argmax()) if self.count else -1,
            last_verifier=self._latest,
            restricted=int(np.where(self._support, self._logits, -np.inf).argmax()) if ready else -1,
            combined=int((self._logits + self._logp).argmax()) if ready else -1,
            mean_upstream=int(self._prob.argmax()) if ready else -1,
        )
