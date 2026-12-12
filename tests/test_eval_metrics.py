"""Regression cases for scientific NL-only evaluation protocol boundaries."""

import unittest

import numpy as np

from inference.evaluation.metrics import score_sequence


class NLMetricTests(unittest.TestCase):
    def test_perfect_box_uses_strict_success_curve_not_mean_iou(self):
        gt = np.array([[10, 10, 20, 20]], dtype=float)
        score = score_sequence(gt, gt, "tnl2k")
        self.assertAlmostEqual(score["auc"], 20 / 21)
        self.assertEqual(score["success_curve"][0], 1.0)
        self.assertEqual(score["success_curve"][-1], 0.0)
        self.assertEqual(score["precision20"], 1.0)
        self.assertEqual(score["norm_precision20"], 1.0)

    def test_bad_nl_initialization_is_not_overwritten(self):
        gt = np.array([[100, 100, 10, 10], [100, 100, 10, 10]], dtype=float)
        pred = np.array([[0, 0, 10, 10], [100, 100, 10, 10]], dtype=float)
        original_pred, original_gt = pred.copy(), gt.copy()
        score = score_sequence(pred, gt, "lasot")
        self.assertAlmostEqual(score["auc"], 10 / 21)
        self.assertEqual(score["precision20"], 0.5)
        self.assertFalse(score["protocol"]["first_frame_gt_override"])
        legacy = score_sequence(pred, gt, "lasot", paper_compat_first_frame=True)
        self.assertAlmostEqual(legacy["auc"], 20 / 21)
        self.assertTrue(legacy["protocol"]["first_frame_gt_override"])
        np.testing.assert_array_equal(pred, original_pred)
        np.testing.assert_array_equal(gt, original_gt)

    def test_invalid_boxes_are_failures_without_forward_fill(self):
        gt = np.repeat([[0, 0, 10, 10]], 5, axis=0)
        pred = np.array(
            [
                [0, 0, 10, 10],
                [0, 0, 0, 10],
                [np.nan, 0, 10, 10],
                [0, 0, -1, 10],
                [np.inf, 0, 10, 10],
            ]
        )
        score = score_sequence(pred, gt, "otb99_lang")
        self.assertEqual(score["invalid_prediction_frames"], 4)
        self.assertEqual(score["success_curve"][0], 0.2)
        self.assertEqual(score["precision20"], 0.2)
        self.assertEqual(score["norm_precision20"], 0.2)

    def test_lasot_absence_counts_as_failure_for_all_three_metrics(self):
        gt = np.repeat([[10, 10, 10, 10]], 2, axis=0)
        score = score_sequence(gt, gt, "lasot_ext", visible=np.array([True, False]))
        self.assertEqual(score["num_frames"], 2)
        self.assertEqual(score["scored_frames"], 2)
        self.assertEqual(score["visible_valid_gt_frames"], 1)
        self.assertAlmostEqual(score["auc"], 10 / 21)
        self.assertEqual(score["precision20"], 0.5)
        self.assertEqual(score["norm_precision20"], 0.5)

    def test_invalid_groundtruth_is_not_a_success(self):
        pred = np.repeat([[10, 10, 10, 10]], 2, axis=0)
        gt = np.array([[10, 10, 0, 0], [10, 10, 10, 10]])
        regular = score_sequence(pred, gt, "lasot")
        mgit = score_sequence(pred, gt, "mgit")
        self.assertEqual(regular["precision20"], 0.5)
        self.assertEqual(regular["scored_frames"], 2)
        self.assertEqual(mgit["precision20_strict"], 1.0)
        self.assertEqual(mgit["scored_frames"], 1)

    def test_precision_boundary_and_normalized_width_height(self):
        gt = np.array([[0, 0, 100, 50]], dtype=float)
        pred = np.array([[20, 0, 100, 50]], dtype=float)
        ordinary = score_sequence(pred, gt, "tnl2k")
        mgit = score_sequence(pred, gt, "mgit")
        self.assertEqual(ordinary["precision20"], 1.0)
        self.assertEqual(ordinary["norm_precision20"], 1.0)
        self.assertEqual(mgit["precision20_strict"], 0.0)
        pred[0, :2] = [0, 20]
        self.assertEqual(score_sequence(pred, gt, "tnl2k")["norm_precision20"], 0.0)

    def test_mgit_visible_denominator_and_101_success_points(self):
        gt = np.repeat([[10, 10, 10, 10]], 2, axis=0)
        score = score_sequence(gt, gt, "mgit", visible=np.array([False, True]))
        self.assertEqual(score["scored_frames"], 1)
        self.assertAlmostEqual(score["auc"], 100 / 101)
        self.assertEqual(score["precision20_strict"], 1.0)
        self.assertEqual(score["np_mgit_inside"], 1.0)
        self.assertEqual(len(score["success_curve"]), 101)

    def test_mgit_np_uses_asymmetric_official_boundaries(self):
        gt = np.repeat([[10, 10, 10, 10]], 4, axis=0)
        # A 1x1 box has center exactly at its XY under the official formula.
        pred = np.array(
            [[10, 15, 1, 1], [20, 15, 1, 1], [15, 10, 1, 1], [15, 20, 1, 1]],
            dtype=float,
        )
        score = score_sequence(pred, gt, "mgit")
        self.assertEqual(score["np_mgit_inside"], 0.5)

    def test_mgit_all_absent_has_no_claimed_score(self):
        gt = np.array([[10, 10, 10, 10]], dtype=float)
        score = score_sequence(gt, gt, "mgit", visible=np.array([False]))
        self.assertFalse(score["available"])
        self.assertEqual(score["scored_frames"], 0)
        self.assertIsNone(score["auc"])
        self.assertIsNone(score["np_mgit_inside"])

    def test_disjoint_box_fails_zero_overlap_threshold(self):
        gt = np.array([[10, 10, 2, 2]], dtype=float)
        pred = np.array([[30, 30, 2, 2]], dtype=float)
        score = score_sequence(pred, gt, "tnl2k")
        self.assertEqual(score["auc"], 0.0)
        self.assertEqual(score["success_curve"][0], 0.0)

    def test_single_pixel_xywh_area(self):
        gt = np.array([[0, 0, 1, 1]], dtype=float)
        self.assertAlmostEqual(score_sequence(gt, gt, "tnl2k")["auc"], 20 / 21)
        pred = np.array([[1, 0, 1, 1]], dtype=float)
        self.assertEqual(score_sequence(pred, gt, "tnl2k")["auc"], 0.0)

    def test_mismatched_or_invalid_inputs_raise(self):
        gt = np.array([[10, 10, 10, 10]], dtype=float)
        cases = [
            ([], gt, None),
            (gt, np.repeat(gt, 2, axis=0), None),
            (gt, gt, np.array([np.nan])),
            (gt, gt, np.array([1, 0])),
        ]
        for pred, truth, visible in cases:
            with self.subTest(pred=pred, truth=truth, visible=visible):
                with self.assertRaises(ValueError):
                    score_sequence(pred, truth, "tnl2k", visible)


if __name__ == "__main__":
    unittest.main()
