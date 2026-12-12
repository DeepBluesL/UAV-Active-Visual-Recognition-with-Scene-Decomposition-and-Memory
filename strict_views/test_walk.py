import unittest
import numpy as np

from .verify_walk import verify
from .protocol import GRID


class WalkTests(unittest.TestCase):
    def base(self):
        h = np.full((605, 6), -1, np.int64)
        h[:, 0] = np.arange(605)
        c = np.full((605, 5), -1, np.int8)
        d = np.zeros(605)
        p = np.zeros((605, 5), np.float32)
        return h, c, d, p

    def test_full_coverage_and_unknown(self):
        h, c, d, p = self.base()
        pred, conflict = verify(h, c, d, p, 'x', np.array([1]))
        self.assertEqual(pred.shape, (605, 7))
        self.assertTrue(np.all(pred == -1))
        self.assertFalse(conflict.any())

    def test_readouts_and_forced_overrides(self):
        h, c, d, p = self.base()
        start = int(np.flatnonzero(GRID[:, 0] == -50)[0])
        dest = start + 1
        h[start, 1] = dest
        c[start, 0] = 0
        d[start] = 10
        p[start] = [.1, .7, .05, .1, .05]
        p[dest] = [.8, .05, .05, .05, .05]
        pred, conflict = verify(h, c, d, p, 'x', np.array([1]))
        self.assertEqual(pred[start].tolist(), [1, 0, 0, 0, 0, 0, 0])
        self.assertTrue(conflict[start])

    def test_repeated_view_must_retain(self):
        h, c, d, p = self.base()
        h[0, 1:3] = [1,0]
        c[0, :2] = [1,0]
        d[0] = 20
        p[0, 0] = 1
        with self.assertRaisesRegex(ValueError,'repeat'):
            verify(h, c, d, p, 'x', np.array([1]))

    def test_same_class_at_new_view_is_new_evidence(self):
        h, c, d, p = self.base()
        h[0, 1:3], c[0, :2], d[0] = [1,2], [0,0], 20
        p[0, 3], p[1, 2], p[2, 3] = 1, 1, 1
        pred, _ = verify(h, c, d, p, 'x', np.array([1]))
        self.assertEqual(pred[0].tolist(), [3,3,3,3,3,3,3])

    def test_move_cannot_exit_held_region(self):
        h, c, d, p = self.base()
        h[165, 1], c[165, 0], d[165] = 220, 1, 10
        with self.assertRaisesRegex(ValueError,'band'):
            verify(h, c, d, p, 'x', np.array([1]))


if __name__ == '__main__':
    unittest.main()
