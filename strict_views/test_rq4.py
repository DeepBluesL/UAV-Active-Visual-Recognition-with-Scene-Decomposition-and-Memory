"""Invariants for the controlled reliability study."""
import unittest
import numpy as np
import torch

from .rq4 import LEVELS, STARTS, pairs
from .rq4_fit import degrade
from .rq4_replay import choices, history_steps, simulate
from .rq4_report import paired
from .protocol import HARD
from .conflict_report import Sample


class EvidenceTests(unittest.TestCase):
    def test_masks_remove_equal_area_and_preserve_source(self):
        x = torch.ones((2,3,128,128))
        a,b = (degrade(x,name) for name in ('center','corners'))
        self.assertEqual(int((a==0).sum()),6*4096)
        self.assertEqual(int((b==0).sum()),6*4096)
        self.assertFalse(((a==0)&(b==0)).any())
        self.assertTrue((x==1).all())
        self.assertIs(degrade(x,128),x)
        for side in (64,32,16,8):
            torch.testing.assert_close(degrade(x,side),x)

    def test_agreement_missing_support_and_scale(self):
        g = np.array([[[0,1],[0,1],[0,1],[0,1]]],np.float32)
        a,b = np.array([1,0,1,1]),np.array([1,1,2,3])
        v = np.broadcast_to(np.array([0,1,1.5,2],np.float32),(len(LEVELS),4,4))
        names,ops = choices(g,a,b,v,np.ones((len(LEVELS),4),np.float32),v[0],1)
        d = dict(zip(names,ops[:,0]))
        self.assertEqual(d['v128'].tolist(),[False,False,True,True])
        self.assertEqual(d['latest128'].tolist(),[True,False,True,True])
        self.assertEqual(d['f128'].tolist(),[False,False,False,True])
        self.assertTrue(d['scale4.0'][2])
        self.assertFalse(d['scale0.25'][2])
        np.testing.assert_array_equal(d['weak_sign'],d['f128'])
        np.testing.assert_array_equal(d['weak_size'],d['f128'])

    def test_invalid_repeat_and_first_valid_overrides(self):
        h = np.array([[*STARTS[:2],STARTS[1],STARTS[2],STARTS[3],-1]])
        q = np.array([[-1,2,2,-1,1,-1]])
        valid = np.array([[False,True,False,False,True,False]])
        a,b = pairs([h[None]],0)
        steps = history_steps(h,q,valid,a*len(STARTS)+b)
        flags = np.zeros((2,1,len(a)),bool)
        flags[0] = True
        end,first,log = simulate(flags,h,q,steps,np.array([4]),[0,1])
        self.assertEqual(end[:,0,0].tolist(),[1,2])
        np.testing.assert_array_equal(first,end)
        self.assertEqual(log[:,0,0].tolist(),[[0,1,1,0,-1],[0,1,1,1,-1]])

    def test_replay_uses_actual_memory_after_equal_labels(self):
        h = np.array([[*STARTS[:3],-1,-1,-1]])
        q = np.array([[1,1,2,-1,-1,-1]])
        a,b = pairs([h[None]],0)
        steps = history_steps(h,q,q>=0,a*len(STARTS)+b)
        flags = np.broadcast_to((a==1)&(b==2),(2,1,len(a))).copy()
        flags[0,0,(a==0)&(b==1)] = True
        end,first,_ = simulate(flags,h,q,steps,np.array([2]),[0,1])
        self.assertEqual(first[:,0,0].tolist(),[2,1])
        np.testing.assert_array_equal(first,end)

    def test_aggregation_counts_target_starts_once(self):
        sample = Sample(HARD)
        x = np.zeros((3,3,len(STARTS)),np.int8)
        x[1] = 1
        delta = paired(x,sample,True)
        self.assertEqual(delta['positive_pairs'],3)
        self.assertEqual(delta['n'],45375)
        np.testing.assert_allclose(delta['ci'],[100/3,100/3])
        self.assertTrue(delta['stable'])
