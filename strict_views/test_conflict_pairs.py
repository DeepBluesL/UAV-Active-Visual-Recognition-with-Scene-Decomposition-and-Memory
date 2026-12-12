"""Controlled examples for event identity, supervision, movement and seed pairing."""
import unittest

import numpy as np

from .conflicts import (STARTS, PERM, first_labels, memory_at, same_distance, changed_groups)
from .conflict_report import channel_counts
from .conflict_cross_report import pool


class ConflictTests(unittest.TestCase):
    def test_first_visible_is_distinct_from_stored_image(self):
        h = np.array([[4,5,6,5,7,8],[0,1,2,-1,-1,-1]])
        labels = np.array([[-1,2,2,2,1,3],[-1,4,4,-1,-1,-1]])
        first, step, old, new = first_labels(h, labels)
        np.testing.assert_array_equal([first,step,old,new], [[1,-1],[4,-1],[2,-1],[1,-1]])
        ops = np.array([[0,0,1,0,0],[0,1,-1,-1,-1]])
        self.assertEqual(memory_at(h,ops,step)[0], 6)
        self.assertEqual(h[0, first[0]], 5)

    def test_permutation_direction_and_identity(self):
        # The rule keeps exactly when the incoming top class occupies channel 1.
        old, new = np.array([0,4]), np.array([1,2])
        rule = (PERM[:,1] == new[:,None])
        choices = np.stack([rule, ~rule, np.ones_like(rule), np.zeros_like(rule)])
        count = channel_counts(np.packbits(choices, axis=-1),old,new)
        np.testing.assert_array_equal(count[1], [[24,24],[-24,-24],[0,0],[0,0]])
        np.testing.assert_array_equal(count[0,0], [-6,-6])

    def test_alternatives_never_escape_x_band(self):
        # First move from x=-20 is along Y. The equally distant +X option is illegal.
        h = np.full((1,len(STARTS),6),-1,int)
        h[0,:,0] = STARTS
        r = 3*55
        h[0,r,1] = STARTS[r]+5
        visible = np.ones(h.shape[:2],bool)
        s,rows,alt = same_distance(h,visible)
        self.assertEqual(set(alt),{STARTS[r]-55,STARTS[r]+1})
        self.assertTrue((rows == r).all() and (s == 0).all())
        visible[0,r+1] = False
        self.assertEqual(same_distance(h,visible)[2].tolist(),[STARTS[r]-55])
        visible[0,r+5] = False
        self.assertEqual(len(same_distance(h,visible)[2]),0)

    def test_placebo_matches_changed_targets(self):
        x = np.zeros((12,280))
        x[:,135] = 1
        x[:6,276] = 1
        x[6:11,275] = 1
        y0 = np.zeros((12,2),bool)
        y1 = y0.copy()
        y1[::2,0] = True
        y1[1::4,1] = True
        (conf,rest,placebo,random), log = changed_groups(x,y0,y1,7)
        self.assertTrue(np.all(conf == ~rest))
        self.assertEqual(conf.sum(),6)
        self.assertEqual(log['conflict_transitions'],log['placebo_transitions'])
        self.assertEqual(placebo.sum(),random.sum())
        self.assertEqual(log['changed_conflicts'],placebo.sum())
        self.assertFalse(np.any((placebo|random) & (y0==y1).all(1)))

    def test_target_seed_not_averaged_away(self):
        data = np.zeros((2,3,3,3,1))
        for a in range(2):
            for s in range(3):
                for t in range(3):
                    data[a,:,s,t,0] = a*100+s*10+t
        val = pool(data,1)
        np.testing.assert_array_equal(val['matched'][0,:,0],[100,111,122])
        np.testing.assert_array_equal(val['within_other'][0,:,0],[115,111,107])
        np.testing.assert_array_equal(val['cross_all'][0,:,0],[10,11,12])
        np.testing.assert_array_equal(val['cross_other'][0,:,0],[15,11,7])

    def test_joint_ordering_preserves_correspondence_and_ties(self):
        import torch
        from .conflict_fit import reorder
        x = torch.zeros(1,280)
        x[0,135:140] = torch.tensor([.4,.4,.2,0,0])
        x[0,275:280] = torch.tensor([.1,.2,.6,.1,0])
        p = torch.as_tensor(PERM)
        z = x.repeat(120,1)
        for i in (135,275):
            z[:, i:i+5] = x[0, i:i+5][p]
        for joint in (True,False):
            self.assertTrue(torch.equal(reorder(z,joint),reorder(x,joint).expand(120,-1)))
        self.assertTrue(torch.equal(reorder(x,True)[0,275:280], torch.tensor([.2,.1,.6,.1,0])))
        self.assertFalse(torch.equal(reorder(x,True),reorder(x,False)))
