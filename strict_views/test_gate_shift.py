"""Boundary tests for the crossed comparison, independent of neural checkpoints."""
import unittest

import numpy as np

from .analyze_axis import pair_table
from .analyze_shift import contributions, replay
from .analyze_targets import decompose_first
from .audit_endpoints import count
from .rule_bounds import rules


class GateShiftTests(unittest.TestCase):
    def test_attribution_recovers_additive_and_splits_interaction(self):
        x = np.array([0,1,4,5,8,9,12,13],float)
        np.testing.assert_allclose(contributions(x),[8,4,1])
        np.testing.assert_allclose(contributions(np.array([0]*7+[12])),[4,4,4])
        np.testing.assert_allclose(contributions(np.ones(8)*99),0)

    def test_first_decision_can_differ_from_final_agreement(self):
        h = np.array([[0,1,2,3,-1,-1],[5,6,5,-1,-1,-1]])
        p = np.eye(5)[[0,1,2,2,3,0,0]]
        acts = np.array([[0,0,0,-1,-1],[0,1,-1,-1,-1]])
        y = np.array([2,0])
        r = count(h,p,acts,y,y)
        self.assertEqual((r['conflicts'],r['first_match'],r['same_on_conflicts']),(1,0,1))
        q = np.where(h>=0,p[h].argmax(2),-1)
        data,_ = replay(q,acts,h,y)
        np.testing.assert_array_equal(data['gate'],y)
        np.testing.assert_array_equal(data['first'],[1,-1])

    def test_all_subset_rules_and_ignored_revisits(self):
        h = np.array([[0,1,2,1,-1,-1],[3,4,5,-1,-1,-1]])
        q = np.array([[-1,0,1,0,-1,-1],[1,0,2,-1,-1,-1]])
        z = rules(q,h)
        self.assertEqual(z.shape,(2,32))
        np.testing.assert_array_equal(z[:,0],[1,2])
        np.testing.assert_array_equal(z[:,2],[0,2])
        np.testing.assert_array_equal(z[:,5],[1,1])
        np.testing.assert_array_equal(z[:,31],z[:,0])

    def test_unseen_and_repeated_evidence_cannot_replace(self):
        h = np.array([[0,1,0,-1,-1,-1]])
        q = np.array([[0,1,0,-1,-1,-1]])
        with self.assertRaisesRegex(ValueError,'Invalid replacement'):
            replay(q,np.array([[0,0,-1,-1,-1]]),h,np.array([1]))

    def test_no_composition_change_for_identical_pair_frequencies(self):
        old = {'previous':np.array([0,1]),'first':np.array([1,2]),
               'keep':np.array([True,False]),'conflict':np.ones(2,bool)}
        new = dict(old,keep=np.array([False,False]))
        r = decompose_first(old,new,np.array([0,2]))
        self.assertEqual(r['frequency_pp'],0)
        self.assertEqual(r['within_pair_pp'],-50)

    def test_altitude_probe_tests_each_other_height_once(self):
        q = np.tile(np.array([1,2,2,2,2]),121)[None,None,:]
        a = pair_table(q,np.array([[[1]]]))
        self.assertEqual(a.shape,(1,1,605*4,3))
        np.testing.assert_array_equal(a.sum((0,1,2)),[484,0,484])


if __name__=='__main__':
    unittest.main()
