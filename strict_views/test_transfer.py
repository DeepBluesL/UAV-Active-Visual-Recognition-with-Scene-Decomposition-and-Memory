"""Regression checks for cohort definitions, legal prefixes and class vetoes."""
import unittest

import numpy as np

from .path_report import equal_prefix, distance
from .transfer_metrics import sweep
from .transfer_report import boot_rate, contrast, decomposition, selectors


class TestTransfer(unittest.TestCase):
    def test_sweep_views_and_budget(self):
        starts = np.arange(605, 1210)
        h = sweep(starts)
        np.testing.assert_array_equal(h[:, 0], starts)
        valid = h >= 0
        self.assertTrue(np.all(~valid | (h//5 == starts[:, None]//5)))
        self.assertTrue(np.all(~valid[:, 1:] | valid[:, :-1]))
        self.assertTrue(np.all(distance(h[None]) <= 40))
        np.testing.assert_array_equal(valid[:5].sum(1), [5,4,3,2,2])
        np.testing.assert_array_equal(h[4], [609,605,-1,-1,-1,-1])

    def test_equal_moves_includes_stops_and_masks_future_operations(self):
        h = sweep(np.array([605,606]))[None]
        short = h.copy()
        short[0,0,1:] = -1
        short[0,1,2:] = -1
        ops = np.zeros((2,4,1,2,5), np.int8)
        pairs = equal_prefix([('first',h,ops),('second',short,ops[:,0])])
        for _,p,a in pairs:
            np.testing.assert_array_equal(p,short)
            np.testing.assert_array_equal(a==-1,np.broadcast_to(short[...,1:]<0,a.shape))
        self.assertEqual(h[0,0,1],606)
        self.assertFalse(ops.any())

    def test_first_evidence_and_repeated_view(self):
        h = np.array([[[0,1,2,3,1,-1]]])
        q = np.array([[[-1,2,4,1,2,-1]]])
        valid = np.array([[[False,True,True,True,False,False]]])
        x = np.eye(5,dtype=np.float32)[q]
        x[q<0] = 0
        op = np.tile([0,0,0,1,-1],(4,1,1,1))
        r = selectors(x,q,valid,h,op)
        self.assertEqual(r['veto_1'].item(),4)
        self.assertEqual(r['latest'].item(),1)
        self.assertEqual(r['18_18'].item(),1)
        for pos,bad in [(0,1),(3,0),(4,0)]:
            broken = op.copy()
            broken[...,pos] = bad
            with self.assertRaises(ValueError):
                selectors(x,q,valid,h,broken)

    def test_paired_decomposition(self):
        parts = decomposition(72,82,79,83)
        self.assertEqual(parts['own_gap'],10)
        self.assertEqual(parts['common_gap'],4)
        self.assertEqual(parts['composition_sum'],6)
        self.assertEqual(parts['r50_composition'],-1)
        effects = contrast([71,81,78,83])
        self.assertEqual(effects['scores']+effects['targets'],effects['joint'])
        self.assertEqual(effects['targets_minus_scores'],3)

    def test_bootstrap_resamples_backgrounds_and_pools_denominators(self):
        equal = np.array([[[1,0],[0,0],[1,1]]],bool)
        mask = np.array([[[1,0],[1,1],[0,0]]],bool)
        draws = np.array([[2,0],[1,1],[0,2]])
        rate = boot_rate(equal,mask,np.array([7,7,8]),draws)
        np.testing.assert_allclose(rate,[100/3,100/3,np.nan])
