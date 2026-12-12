"""Negative and boundary tests for the stricter evaluation."""
import unittest

import numpy as np

from .active import region_graph
from .audit_ids import check_ids
from .packet import predictions
from .protocol import bands
from .summarize import METHODS, paired


class EvaluationTests(unittest.TestCase):
    def test_invalid_endpoints_never_query_a_hidden_target(self):
        for axis in ('x','y'):
            for fold in range(3):
                for region in bands(axis,fold):
                    valid, nxt = region_graph(region)
                    self.assertTrue(region[nxt[region]].all())
                    self.assertFalse(valid[~region].any())
                    source, action = np.nonzero(~valid)
                    np.testing.assert_array_equal(nxt[source,action],source)
                    self.assertTrue(valid[region,24].all())

    def test_changed_fit_ids_rejected_even_with_correct_count(self):
        with self.assertRaisesRegex(AssertionError,'mismatch'):
            check_ids(np.array([1,7]),np.array([1,6]),'fit_ids','x1_42')

    def streams(self):
        probs = {}
        for key in ['crop','geometry','aug_crop','aug_geometry','xyz','frame']:
            p = np.zeros((1 if key in ('xyz','frame') else 3, 3, 5),np.float32)
            p[...,int('geometry' in key)] = 1
            probs[key] = p
        valid = np.array([[1,1,0],[1,0,0],[0,0,0]],dtype=bool)
        return probs, valid

    def test_missing_evidence_and_single_stream_noise(self):
        probs,valid = self.streams()
        result = predictions(probs,valid)
        self.assertTrue((result[:,:,2]==-1).all())
        self.assertEqual(result[1,METHODS.index('fusion'),1],-1)
        self.assertEqual(result[1,METHODS.index('fusion_crop_only_noise'),1],1)
        self.assertEqual(result[1,METHODS.index('fusion_coords_only_noise'),1],0)
        self.assertEqual(result[2,METHODS.index('frame'),1],0)

    def test_invalid_probabilities_and_resurrected_boxes_rejected(self):
        probs,valid = self.streams()
        probs['crop'][2,0,0] = np.nan
        with self.assertRaisesRegex(ValueError,'probabilities'):
            predictions(probs,valid)
        probs,valid = self.streams()
        valid[1,2] = True
        with self.assertRaisesRegex(ValueError,'box state'):
            predictions(probs,valid)

    def test_group_resampling_keeps_all_seeds_and_scene_weights(self):
        a = np.array([[[1,1],[1,0],[0,0]]]*2,dtype=bool)
        b = np.array([[[0,0],[0,0],[1,1]]]*2,dtype=bool)
        report = paired(a,b,np.array([1,1,2]))
        self.assertEqual(report['component_count'],2)
        self.assertEqual(report['component_bootstrap_pp'],[-100.,75.])
        self.assertAlmostEqual(report['delta_pp'],100/6)
        self.assertEqual((report['rescue'],report['harm']),(6,4))
        self.assertEqual(paired(a,a,np.arange(3))['component_bootstrap_pp'],[0.,0.])
