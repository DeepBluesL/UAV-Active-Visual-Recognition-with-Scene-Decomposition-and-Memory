"""Small, archive-independent checks for the decisions and split constraints."""
from types import SimpleNamespace
import unittest
import numpy as np

from .common import bands, side, GRID
from .data import STARTS, check_estimate
from .expand import union_rank, Gather
from .five_way import DESIGNS, fuse, mix
from .inference import fold_for
from .metrics import compare, populations
from .pooling import Visits
from .readout import ViewReadout
from .replay import votes
from .stress import relative_weight, confidence_weight


class SplitTests(unittest.TestCase):
    def test_training_and_held_bands(self):
        mask = np.array([fold_for(i) for i in range(605)])
        self.assertEqual(np.bincount(mask).tolist(), [220, 220, 165])
        for f, n in enumerate([1650, 1375, 1925]):
            fit, test = bands('x', f)
            self.assertEqual(int(fit.sum()*5), n)
            np.testing.assert_array_equal(test, mask == f)
            self.assertGreaterEqual(abs(GRID[fit, 0, None] - GRID[test, 0]).min(), 20)

    def test_reject_scene_or_class_index(self):
        for v in (-1, 605, 72000, True, 5.0, '15'):
            with self.assertRaises(ValueError):
                fold_for(v)

    def test_patch_grid(self):
        self.assertEqual(side('dino', 'native'), 14*9)
        self.assertEqual(side('dino', '224'), 14*16)
        self.assertEqual(side('swin', 'native'), 128)


class MemoryTests(unittest.TestCase):
    def test_no_view_and_duplicate(self):
        mem = ViewReadout()
        self.assertFalse(mem.observe(4))
        self.assertEqual(set(mem.decide().values()), {-1})
        self.assertTrue(mem.observe(5, [0, 1, 4, 0, 0]))
        self.assertFalse(mem.observe(5, [999, 1, 4, 0, 0]))
        self.assertEqual(mem.count, 1)
        self.assertEqual(mem.decide()['open'], 2)
        self.assertEqual(mem.decide()['restricted'], -1)

    def test_output_support_and_same_label_updates(self):
        mem = ViewReadout()
        p = [.1, .7, .1, .05, .05]
        mem.observe(1, [0, 1, 5, 0, 0], p)
        mem.observe(2, [0, 2, 0, 0, 0], p)
        self.assertEqual(mem.count, 2)
        self.assertEqual(mem.decide(), dict(open=2, restricted=1, last_verifier=1,
                                            combined=1, mean_upstream=1))
        mem.observe(3, [0, 0, 0, 5, 0])
        self.assertEqual(mem.decide()['mean_upstream'], -1)
        self.assertEqual(mem.decide()['restricted'], -1)

    def test_invalid_view_is_atomic(self):
        mem = ViewReadout()
        for z, p in (([0]*4, None), ([np.nan]*5, None), ([0]*5, [1]*5),
                     ([0]*5, [-1, 0, 2, 0, 0]), (None, [.2]*5)):
            with self.assertRaises(ValueError):
                mem.observe(0, z, p)
        self.assertEqual(mem.count, 0)
        self.assertTrue(mem.observe(0, [0]*5, [.2]*5))
        self.assertEqual(set(mem.decide().values()), {0})

    def test_nested_ranks_with_ties_and_absence(self):
        a, b = STARTS[:2]
        h = np.array([[[a,b,a,-1],[b,-1,-1,-1]]]*3)
        p = np.array([[[.45,.45,.1,0,0],[0,0,.55,.45,0]]]*3)
        path = SimpleNamespace(history=h, prob=p, labels=np.array([[[0,2,0,-1],[2,-1,-1,-1]]]*3),
                               valid=np.array([[[1,1,0,0],[0,0,0,0]]]*3, dtype=bool),
                               conflict=np.array([[True, False]]*3))
        visit = Visits(path)
        rank = union_rank(path, visit)
        self.assertEqual(rank[0].tolist(), [[1,2,1,2,5],[6]*5])
        result = Gather(visit).decode(p)
        self.assertEqual(result[0].tolist(), [2,-1])

    def test_gate_controls_same_label_and_unsupported_actions(self):
        p = np.eye(5)[[1, 1, 0, 2]]
        a, b = np.array([0, 2, 0]), np.array([1, 3, 3])
        gate = np.broadcast_to([0., 1.], (3, 3, 2))
        scores = np.zeros((1, 4, 5))
        scores[:, :, 2] = 4.
        decisions = votes(a, b, p, gate, scores, 1)
        self.assertFalse(decisions[:, :, :2].any())
        self.assertTrue(decisions[1:, :, 2].all())
        self.assertFalse(decisions[0].any())


class FusionTests(unittest.TestCase):
    def test_weights_and_single_expert_limits(self):
        x = np.arange(10).reshape(2, 5)
        np.testing.assert_array_equal(mix(x, -x, [0, np.inf]), [x[0], -x[1]])
        np.testing.assert_array_equal(mix(x, -x, 1.), np.zeros_like(x))

    def test_agreement_and_shift_invariance(self):
        models = {k: dict(mu=[0]*n, sd=[1]*n, coef=[1.]+[.1]*n) for k,n in DESIGNS.items()}
        p = np.array([[.6,.1,.1,.1,.1], [.1,.6,.1,.1,.1]])
        z = np.array([[3.,0,0,0,0]]*2)
        record = dict(fixed=1., models=models)
        a = fuse(p, z, np.ones(2), record)
        b = fuse(p, z+10., np.ones(2), record)
        self.assertTrue(np.allclose(a['quality'][0], a['equal'][0]))
        for k in a:
            np.testing.assert_allclose(a[k]-a[k][:,:1], b[k]-b[k][:,:1], atol=1.e-10)
        with self.assertRaises(ValueError):
            fuse(p/2., z, np.ones(2), record)

    def test_quality_symmetry_and_uniform_fallback(self):
        x = np.array([-2., 0., 1., .1])
        y = np.zeros_like(x)
        np.testing.assert_allclose(relative_weight(x, y, 1.), 1-relative_weight(y, x, 1.))
        self.assertEqual(relative_weight(-2., -2., .1), .5)
        np.testing.assert_allclose(confidence_weight(np.full((1,5), .2), np.zeros((1,5))), [.5])
        with self.assertRaises(ValueError):
            relative_weight(3., 5., 0.)

    def test_paired_counts_preserve_each_source_and_condition(self):
        s = populations()['hard_no_hatch']
        a = np.broadcast_to(s.mask, (2,3,*s.mask.shape)).copy()
        b = np.zeros_like(a)
        b[:,1] = a[:,1]
        row = compare(a, b, s, detail=True)
        self.assertAlmostEqual(row['pct'], 200./3.)
        self.assertEqual((row['n'],row['groups'],row['decisions'],row['rescued']),
                         (36300,19,217800,145200))
        np.testing.assert_allclose(row['ci'], [200./3.]*2)

    def test_pooled_seed_ties_are_exact(self):
        sample = populations()['hard_no_hatch']
        a = np.zeros((5, 3, *sample.mask.shape), bool)
        b = np.zeros_like(a)
        start, next_view, last = np.flatnonzero(sample.mask[0])[:3]
        # Five levels yield fractions such as 0.2 and 0.6 if divided too soon.
        a[:1, :, :, start] = True
        a[:2, :, :, next_view] = True
        b[:3, :, :, last] = True
        row = compare(a, b, sample, detail=True)
        self.assertEqual(row['positive_pairs'], 0)
        self.assertEqual(row['tied_pairs'], 9)
        self.assertFalse(row['stable'])
        self.assertEqual(row['improved_groups'] + row['worse_groups'], 0)
        self.assertEqual(row['ci'], [0., 0.])
        np.testing.assert_array_equal(row['grid'], np.zeros((3, 3)))

    def test_recount_requires_exact_counts_and_structures(self):
        data = {'n': 7, 'stable': True, 'ci': [1., 2.]}
        check_estimate(dict(data, ci=[1.+1.e-13, 2.]), data, 'test')
        for update in (dict(n=8), dict(stable=1), dict(ci=[1.]),
                       dict(ci=[1.0001, 2.]), dict(ci=[np.nan, 2.])):
            with self.assertRaises(ValueError):
                check_estimate(dict(data, **update), data, 'test')


if __name__ == '__main__':
    unittest.main()
