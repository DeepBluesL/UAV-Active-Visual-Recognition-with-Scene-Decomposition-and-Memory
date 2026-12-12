"""Small deterministic checks for candidate support, pooling and masking."""
import unittest
import numpy as np
import torch

from .reliability import precision_prior, cohort
from .reliable_report import demand, counts, comparison
from .reliable_replay import choose_support
from .reliable_fit import ridge, calibrate
from .protocol import HARD, LABELS
from .conflict_report import Sample


class ReliabilityTests(unittest.TestCase):
    def test_precision_is_invariant_to_class_imbalance(self):
        matrix = np.array([[0,0,0,0,0],[2,6,2,0,0],[0,1,9,0,0],[0,1,0,8,1],[2,1,1,0,6]])
        base = precision_prior(matrix)
        np.testing.assert_allclose(precision_prior(matrix*np.arange(1,6)[:,None]),base)
        self.assertEqual(base[0],0)
        self.assertGreater(base[2],base[1])

    def test_class_equivariance_and_no_third_choice(self):
        old = torch.tensor([0,1,2,1])
        new = torch.tensor([1,0,3,1])
        a = torch.tensor([[1.,3.,100.,0.,0.]]).repeat(4,1)
        b = a.clone()
        base = torch.tensor([[0.,1.]]).repeat(4,1)
        available = torch.ones(5,dtype=torch.bool)
        def evaluate(u,v,x,y):
            return choose_support('paired',base,u,v,x,y,None,available)
        r = evaluate(old,new,a,b)
        self.assertEqual(r.argmax(1).tolist(),[0,1,1,1])
        perm = torch.tensor([4,0,3,2,1])
        torch.testing.assert_close(r,evaluate(perm.argsort()[old],perm.argsort()[new],a[:,perm],b[:,perm]))
        available[0] = False
        torch.testing.assert_close(evaluate(old,new,a,b)[:2],base[:2])

    def test_joint_support_uses_both_observed_frames(self):
        a = torch.tensor([[4.,9.,0.,0.,0.]])
        b = torch.tensor([[0.,3.,0.,0.,0.]])
        args = (torch.zeros(1,2),torch.tensor([0]),torch.tensor([1]),a,b,None,torch.ones(5,dtype=torch.bool))
        self.assertEqual(choose_support('own_frame',*args).argmax().item(),1)
        self.assertEqual(choose_support('paired',*args).argmax().item(),0)

    def test_lazy_counts_reuse_memory_and_skip_repeats(self):
        labels = np.array([[[2,2,1,1,0,-1]]])
        valid = np.array([[[1,1,1,0,1,0]]],bool)
        actions = np.array([[[[0,1,1,0,-1]]]])
        self.assertEqual(demand(labels,valid,actions,False).item(),3)
        self.assertEqual(demand(labels,valid,actions,True).item(),2)

    def test_ridge_missing_class_and_group_boundary(self):
        x = torch.tensor([[1.,0.],[1.,0.],[0.,1.],[0.,1.]])
        y = torch.tensor([1,1,4,4])
        w,b,c = ridge(x,y)
        self.assertEqual(c.tolist(),[1,4])
        z = (x@w+b).numpy()
        self.assertGreater(calibrate(z,np.array([0,0,1,1])),1.)
        all_ids, groups = cohort(False)
        reduced,_ = cohort(True)
        self.assertEqual((len(all_ids),len(reduced)),(82,67))
        self.assertFalse((LABELS[reduced-1]==0).any())
        self.assertFalse(set(groups[all_ids-1]) & set(groups[HARD-1]))

    def test_no_double_count_in_transfer(self):
        mask = Sample(HARD[LABELS[HARD-1]!=0])
        base = np.zeros((3,*mask.mask.shape),bool)
        x = base.copy()
        x[0] = True
        result = comparison(x,base,mask)
        self.assertAlmostEqual(result['pct'],100/3)
        self.assertEqual(result['n'],36300)
        self.assertEqual(result['positive_pairs'],3)

    def test_rescue_minus_harm_is_net(self):
        x = np.array([[[1,0,0,3,-1]]])
        y = np.array([[[0,2,0,0,-1]]])
        result = counts(x,y,np.ones(5,bool),0)
        self.assertEqual((result['rescued'],result['harmed'],result['net']),(2,1,1))
