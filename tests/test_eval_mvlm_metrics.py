"""Pinned MVLM scoring boundaries, independent of the external reference clone."""

import unittest

import numpy as np

from inference.evaluation.mvlm_metrics import (
    PROTOCOL,
    REFERENCE_COMMIT,
    aggregate_mvlm,
    score_sequence_mvlm,
)


class MVLMMetricTests(unittest.TestCase):
    def test_first_frame_override_uses_original_gt_without_mutating_inputs(self):
        truth = np.array([[100, 100, 10, 10], [100, 100, 10, 10]], dtype=float)
        prediction = np.array([[0, 0, 10, 10], [100, 100, 10, 10]], dtype=float)
        visible = np.array([True, True])
        originals = [value.copy() for value in (prediction, truth, visible)]
        score = score_sequence_mvlm(prediction, truth, "lasot", visible)

        self.assertEqual(score["success_curve"], [1.0] * 20 + [0.0])
        self.assertEqual(score["precision20"], 1.0)
        self.assertEqual(score["norm_precision20"], 1.0)
        self.assertEqual(score["protocol"]["name"], PROTOCOL)
        self.assertEqual(score["protocol"]["reference_commit"], REFERENCE_COMMIT)
        self.assertTrue(score["protocol"]["first_frame_gt_override"])
        self.assertFalse(score["protocol"]["gt_used_for_initialization"])
        self.assertEqual(score["protocol"]["annotation_source"], "original dataset GT")
        for value, original in zip((prediction, truth, visible), originals):
            np.testing.assert_array_equal(value, original)

    def test_zero_size_repair_precedes_override_and_propagates_causally(self):
        truth = np.repeat([[0, 0, 10, 10]], 3, axis=0)
        prediction = np.array([[100, 0, 10, 10], [0, 0, 0, 10], [0, 0, 10, 0]])
        original = prediction.copy()
        score = score_sequence_mvlm(prediction, truth, "tnl2k")
        third = float(np.float32(1 / 3))

        # Both repairs inherit the original displaced first box, not row-zero GT.
        self.assertEqual(score["success_curve"], [third] * 20 + [0.0])
        self.assertEqual(score["precision20"], third)
        self.assertEqual(score["norm_precision20"], third)
        self.assertEqual(score["invalid_prediction_frames"], 2)
        np.testing.assert_array_equal(prediction, original)

    def test_all_zero_outputs_keep_public_precision_behavior(self):
        truth = np.repeat([[0, 0, 10, 10]], 3, axis=0)
        score = score_sequence_mvlm(np.zeros((3, 4)), truth, "tnl2k")

        # Later zero boxes have center (-.5, -.5), within 20 pixels of this GT.
        # The scorer must not silently substitute a separate failure policy.
        self.assertEqual(score["precision20"], 1.0)
        self.assertEqual(score["norm_precision20"], float(np.float32(1 / 3)))
        self.assertEqual(score["success_curve"][0], float(np.float32(1 / 3)))
        self.assertEqual(score["invalid_prediction_frames"], 3)

    def test_invalid_gt_counts_as_normalized_precision_success(self):
        truth = np.array([[0, 0, 10, 10], [0, 0, 0, 0]], dtype=float)
        prediction = np.repeat([[0, 0, 10, 10]], 2, axis=0)
        score = score_sequence_mvlm(prediction, truth, "tnl2k")

        self.assertEqual(score["scored_frames"], 2)
        self.assertEqual(score["valid_gt_frames"], 1)
        self.assertEqual(score["success_curve"], [0.5] * 20 + [0.0])
        self.assertEqual(score["precision20"], 0.5)
        self.assertEqual(score["normalized_precision_curve"], [1.0] * 51)

    def test_lasot_invisibility_fails_np_but_visible_invalid_gt_keeps_minus_one(self):
        truth = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 0, 0]])
        prediction = np.repeat([[0, 0, 10, 10]], 3, axis=0)
        score = score_sequence_mvlm(prediction, truth, "lasot", [True, False, True])

        self.assertEqual(score["scored_frames"], 3)
        self.assertEqual(score["visible_valid_gt_frames"], 1)
        self.assertEqual(score["precision20"], float(np.float32(1 / 3)))
        self.assertEqual(score["norm_precision20"], float(np.float32(2 / 3)))
        self.assertFalse(score["protocol"]["exclude_invalid_frames"])

    def test_normalized_centers_are_divided_before_subtraction(self):
        truth = np.array([[0, 0, 100, 100], [1e15, 0, 100, 100]])
        prediction = truth.copy()
        prediction[1, 0] += 20
        score = score_sequence_mvlm(prediction, truth, "tnl2k")

        # Public separate division gives .201171875, whereas delta/100 gives .2.
        self.assertEqual(score["precision20"], 1.0)
        self.assertEqual(score["norm_precision20"], 0.5)
        self.assertEqual(score["normalized_precision_curve"][21], 1.0)

    def test_success_thresholds_preserve_torch_arange_rounding(self):
        truth = np.repeat([[0.0, 0.0, 40.0, 1.0]], 2, axis=0)
        prediction = truth.copy()
        prediction[1, 2] = np.nextafter(30.0, np.inf)
        score = score_sequence_mvlm(prediction, truth, "tnl2k")

        # Frame 1 IoU equals .7500000000000001; strict comparison must reject it.
        self.assertEqual(score["overlap_thresholds"][15], 0.7500000000000001)
        self.assertEqual(score["success_curve"][14], 1.0)
        self.assertEqual(score["success_curve"][15], 0.5)
        self.assertEqual(score["success_curve"][20], 0.0)

    def test_precision_includes_exact_twenty_pixel_boundary(self):
        truth = np.repeat([[0, 0, 100, 50]], 2, axis=0)
        prediction = truth.copy()
        prediction[1, 0] = 20
        score = score_sequence_mvlm(prediction, truth, "tnl2k")

        self.assertEqual(score["precision_curve"][19], 0.5)
        self.assertEqual(score["precision_curve"][20], 1.0)
        self.assertEqual(score["norm_precision20"], 1.0)

    def test_invalid_prediction_is_rejected_even_on_overridden_first_frame(self):
        truth = np.repeat([[0, 0, 10, 10]], 2, axis=0).astype(float)
        for column, invalid in ((0, np.nan), (2, -1), (3, -1)):
            with self.subTest(column=column, value=invalid):
                prediction = truth.copy()
                prediction[0, column] = invalid
                with self.assertRaisesRegex(
                    ValueError, "NaN or negative-size predictions"
                ):
                    score_sequence_mvlm(prediction, truth, "tnl2k")

    def test_nan_annotation_is_rejected(self):
        truth = np.array([[np.nan, 0, 10, 10]])
        with self.assertRaisesRegex(ValueError, "NaN annotations"):
            score_sequence_mvlm([[0, 0, 10, 10]], truth, "tnl2k")

    def test_infinite_prediction_coordinate_is_not_broadly_rejected(self):
        truth = np.repeat([[0, 0, 10, 10]], 2, axis=0)
        prediction = np.array([[0, 0, 10, 10], [np.inf, 0, 10, 10]])
        score = score_sequence_mvlm(prediction, truth, "tnl2k")

        self.assertEqual(score["success_curve"][0], 0.5)
        self.assertEqual(score["precision20"], 0.5)
        self.assertEqual(score["norm_precision20"], 0.5)

    def test_extension_aliases_explicitly_apply_lasot_visibility_rules(self):
        truth = np.repeat([[0, 0, 10, 10]], 2, axis=0)
        for dataset in ("lasot-ext", "lasot_ext"):
            with self.subTest(dataset=dataset):
                score = score_sequence_mvlm(truth, truth, dataset, [True, False])
                self.assertEqual(score["norm_precision20"], 0.5)
                self.assertEqual(score["protocol"]["source_dataset"], "lasot-ext")
                self.assertEqual(score["protocol"]["scorer_dataset"], "lasot")
                self.assertIn(
                    "no native MVLM extension loader",
                    score["protocol"]["compatibility_scope"],
                )

    def test_otb_alias_uses_public_dataset_name(self):
        truth = [[0, 0, 10, 10]]
        for dataset in ("otb99-lang", "otb99_lang"):
            with self.subTest(dataset=dataset):
                score = score_sequence_mvlm(truth, truth, dataset)
                self.assertEqual(score["protocol"]["scorer_dataset"], "otb99_lang")

    def test_mgit_has_no_silent_generic_mvlm_mapping(self):
        truth = [[0, 0, 10, 10]]
        for dataset in ("mgit", "videocube"):
            with self.subTest(dataset=dataset):
                with self.assertRaisesRegex(ValueError, "MVLM profile is not defined"):
                    score_sequence_mvlm(truth, truth, dataset)

    def test_complete_output_and_binary_visibility_contracts(self):
        truth = np.repeat([[0, 0, 10, 10]], 2, axis=0)
        with self.assertRaisesRegex(ValueError, "complete frame output"):
            score_sequence_mvlm(truth[:1], truth, "tnl2k")
        for visible in ([True], [0, 2], [0, np.nan]):
            with self.subTest(visible=visible):
                with self.assertRaisesRegex(ValueError, "one binary label per frame"):
                    score_sequence_mvlm(truth, truth, "lasot", visible)

    def test_aggregate_uses_equal_sequence_float32_curves_and_percent_reduction(self):
        scores = []
        for count in (3, 7, 17):
            truth = np.repeat([[0, 0, 10, 10]], count, axis=0)
            prediction = np.repeat([[100, 0, 10, 10]], count, axis=0)
            scores.append(score_sequence_mvlm(prediction, truth, "tnl2k"))

        # Values independently reproduced with the pinned public plot functions.
        # They distinguish macro weighting, float32 reduction and percent order.
        expected = {
            "auc": 0.16984573364257813,
            "precision20": 0.1783380126953125,
            "norm_precision20": 0.1783380126953125,
        }
        self.assertEqual(aggregate_mvlm(scores), expected)
        self.assertNotEqual(
            expected["auc"], sum(s["auc"] for s in scores) / len(scores)
        )
        self.assertNotAlmostEqual(expected["precision20"], 3 / (3 + 7 + 17))


if __name__ == "__main__":
    unittest.main()
