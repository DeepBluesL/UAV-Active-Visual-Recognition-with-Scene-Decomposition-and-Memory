"""Regression tests for the label-free router and grouped fit records."""
import unittest
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .adaptive_fusion import PAPER, evidence, logistic, multiplier, fit_router
from .fusion_fit import audit
from .fusion_inference import fuse, load_router
from .fusion_quality import sharpness
from .fusion_replay import with_mixed, N
from .protocol import read


class AdaptiveTests(unittest.TestCase):
    def test_intercept_matches_weighted_disagreement_odds(self):
        x = np.zeros((4,0))
        with threadpool_limits(limits=1):
            model = logistic(x,np.array([True,False,True,True]),np.zeros(4),np.ones(4))
        np.testing.assert_allclose(multiplier(model,x),3.,rtol=1e-6)

    def test_grid_is_paired_and_prefers_unit_on_tie(self):
        g = np.tile(np.array([-1.,1.,-1.,1.]),3)
        y = np.tile([True,True,False,False],3)
        with threadpool_limits(limits=1):
            result = fit_router(g,-g*.7,np.zeros((12,7)),y,np.repeat(np.arange(3),4))
        self.assertEqual(result['fixed'],1.)
        self.assertEqual(result['disagreements'],[4]*3)

    def test_features_are_invariant_to_class_permutation_and_order(self):
        gen = np.random.default_rng(3)
        old,new = gen.normal(size=(2,5,5))
        p = np.eye(5)
        q = np.roll(p,1,axis=1)
        g = np.array([-1.,2.,-3.,-2.,3.])
        d,x = evidence(g,old,new,p,q,0)
        idx = [2,4,1,0,3]
        dd,xx = evidence(-g,new[:,idx],old[:,idx],q[:,idx],p[:,idx],0)
        np.testing.assert_allclose(d,-dd)
        np.testing.assert_allclose(x,xx)

    def test_disagreement_only_and_memory_overrides(self):
        po = np.eye(5)[[1,1,1,0,1,1,1,1]]
        pn = np.eye(5)[[2,2,1,2,2,2,2,2]]
        po[4] = 0
        pn[5] = 0
        s = np.tile([0.,0.,1.,0.,0.],(8,1))
        gate = np.tile([0.,1.],(8,1))
        gate[5:7] = [1.,0.]
        gate[7] = [1.,0.]
        router = dict(omit=1,rule='sharpness',model=dict(coef=[0.,1.],mu=[0.],sd=[1.]))
        sharp = np.array([3.,-3.,3.,3.,3.,3.,3.,3.])
        take,w = fuse(router,gate,po,pn,s,s,np.arange(8)==6,sharp,sharp)
        self.assertEqual(take.tolist(),[True,False,False,False,True,False,False,True])
        self.assertEqual(np.flatnonzero(np.isfinite(w)).tolist(),[0,1])
        self.assertGreater(w[0],w[1])

    def test_mixed_visits_balance_every_view(self):
        table = np.broadcast_to(np.arange(7)[:,None],(7,N))
        extra = with_mixed(table)[7:]
        np.testing.assert_array_equal(np.sort(extra,axis=0),table[:5])
        np.testing.assert_array_equal(extra,with_mixed(table)[7:])

    def test_detail_measure_handles_flat_images(self):
        img = torch.zeros(2,3,128,128)
        img[1,:,:,1::2] = 1.
        q = sharpness(img)
        self.assertTrue(torch.isfinite(q).all())
        self.assertGreater(q[1],q[0])

    def test_held_group_reuse_is_rejected(self):
        log = read(PAPER/'fits.json')['oof']
        audit(log)
        row = log['folds']['all_train_x0']['splits'][0]
        row['train'][0] = row['valid'][0]
        with self.assertRaises(ValueError):
            audit(log)

    def test_archived_source_and_seed(self):
        for rule in ('adaptive','joint','sharpness'):
            router = load_router(18,0,42,rule=rule)
            self.assertEqual(router['rule'],rule)
            self.assertEqual(router['omit'],0)
            self.assertEqual(len(router['model']['coef']),{'adaptive':8,'joint':9,'sharpness':2}[rule])
