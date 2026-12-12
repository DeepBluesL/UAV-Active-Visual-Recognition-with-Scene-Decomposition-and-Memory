"""Protocol invariants for strict-view exploratory splits."""
import unittest

import numpy as np

from . import prepare, protocol


class ProtocolTests(unittest.TestCase):
    def test_transitive_component_exclusion_and_split_graph(self):
        # Training scene 1 only connects to test scene 21 via training scene 2.
        record = {'border_pairs': [[1, 2, 0.1]], 'near_pairs': [[2, 21]]}
        fit, parked, groups = protocol.partition(record)
        self.assertNotIn(1, fit)
        self.assertIn(1, parked)
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(groups[1], groups[20])
        self.assertFalse(set(groups[fit - 1]) & set(groups[protocol.TEST - 1]))
        self.assertTrue(np.all(np.isin(parked, protocol.TRAIN)))

    def test_canonical_split_excludes_scene_zero_and_crossing_components(self):
        self.assertTrue(np.all(protocol.TRAIN >= 1))
        self.assertNotIn(0, protocol.TRAIN)
        edges = protocol.read(protocol.DOCS / 'context_edges.json')
        fit, parked, groups = protocol.partition(edges)
        self.assertFalse(set(groups[fit - 1]) & set(groups[protocol.TEST - 1]))
        self.assertTrue(np.all(np.isin(parked, protocol.TRAIN)))

    def test_x_y_view_gap_and_exact_once_scoring(self):
        visible = np.ones((150, 605), dtype=bool)
        for axis in ('x', 'y'):
            score_count = np.zeros(605, dtype=np.uint8)
            coordinate = protocol.GRID[:, 0 if axis == 'x' else 1]
            for fold in range(3):
                source, scene, scored = protocol.masks(
                    visible, protocol.TRAIN, axis, fold)
                score_count += scored.astype(np.uint8)
                block = np.unique(coordinate[scored])
                self.assertTrue(len(block))
                self.assertFalse(np.any(source[:, scored]))
                self.assertFalse(np.any(scene[:, scored]))
                for value in block:
                    self.assertFalse(np.any(source[:, np.abs(coordinate-value) <= 10]))
                    self.assertFalse(np.any(scene[:, np.abs(coordinate-value) <= 10]))
            np.testing.assert_array_equal(score_count, np.ones(605, dtype=np.uint8))

    def test_matched_counts_per_training_scene_and_class(self):
        rng = np.random.default_rng(17)
        visible = rng.random((150, 605)) > 0.2
        fit, _, _ = protocol.partition({'border_pairs': [], 'near_pairs': []})
        for fold in range(3):
            source, scene, _ = protocol.masks(visible, fit, 'matched', fold)
            allowed, _ = protocol.bands('x', fold)
            self.assertEqual(len(set(source.sum(axis=1).tolist())), 1)
            self.assertTrue(np.all(source.sum(axis=1)==allowed.sum()))
            for s in fit:
                self.assertEqual(int(scene[s-1].sum()), int((visible[s-1] & allowed).sum()))
            counts = np.array([scene[(protocol.LABELS == label)].sum()
                               for label in range(5)])
            self.assertTrue(np.all(counts > 0))

    def test_unseen_instance_claim_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Only same-asset'):
            protocol.claim_guard('unseen_instance')
        protocol.claim_guard('same_asset')

    def test_jitter_is_deterministic_and_keeps_empty_boxes_empty(self):
        boxes = np.array([[0, 0, 0, 0], [20, 30, 80, 90],
                          [250, 250, 256, 256]], dtype=np.int16)
        first = prepare.jitter(boxes, 7, 2)
        second = prepare.jitter(boxes, 7, 2)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first[0], np.zeros(4, dtype=np.int16))
        self.assertTrue(np.all((first >= 0) & (first <= 256)))

    def test_hatchback_identity_uses_internal_asset_name(self):
        name = ('x_-10.00_y_-10.00_z_-100.00_tar_SM_Hatchback_11_'
                'scene201_bboxcrop.png')
        label, view, asset = prepare.identity(name)
        self.assertEqual(label, protocol.CLASSES.index('Hatchback'))
        expected_view = int(np.flatnonzero(np.all(
            protocol.GRID == (-10, -10, -100), axis=1))[0])
        self.assertEqual(view, expected_view)
        self.assertEqual(asset, 'SM_Hatchback_11')


if __name__ == '__main__':
    unittest.main()
