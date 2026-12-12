"""WebUAV-3M MMOT overall OPE, pinned to the dataset authors' public scorer.

NL-only predictions remain untouched. The first-frame GT substitution is applied
to a private scoring copy, as in MMOT. In particular, this profile does not mask
``absent.txt`` or silently repair degenerate/nonfinite boxes. Its principal NP is
the mean of the 51-point normalized-precision curve, not NP at 0.20.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy

import numpy as np


UPSTREAM_COMMIT = "d8be1cecf3aeefc05f550035a6eed161e12b7baa"
PROTOCOL_ID = "webuav-mmot-d8be1cec-v1"
UPSTREAM_REPOSITORY = "https://github.com/983632847/Awesome-Multimodal-Object-Tracking"
UPSTREAM_SOURCES = {
    "MMOT_Evaluation_Toolkit/got10k/experiments/webuav3m.py": "3acf4be4c61c55debfac87802fba39235ec00d2f010e73050fe2f8268f99f61c",
    "MMOT_Evaluation_Toolkit/got10k/utils/metrics.py": "f6c8b29dc33a3f28a18e1c788cf6ae8c4c4b30dfe5982f0078ab8447ed61d68c",
}
PROTOCOL = {
    "name": PROTOCOL_ID,
    "upstream_repository": UPSTREAM_REPOSITORY,
    "upstream_commit": UPSTREAM_COMMIT,
    "upstream_sha256": UPSTREAM_SOURCES,
    "first_frame_gt_override": True,
    "first_frame_override_scope": "scoring_copy_only",
    "inference_initialization": "natural_language_only",
    "denominator": "all_frames",
    "absence_mask": False,
    "groundtruth": "original_xywh",
    "xywh_origin_translation": 0,
    "prediction_clipping": False,
    "invalid_prediction_forward_fill": False,
    "invalid_box_policy": "upstream_arithmetic_no_validity_mask_nan_comparisons_false",
    "overlap_comparison": ">",
    "overlap_bins": 21,
    "precision_comparison": "<=",
    "normalized_precision_definition": "mean_curve_0_to_0.50_step_0.01",
    "aux_normalized_precision_definition": "normalized_center_error_le_0.20",
    "sequence_weighting": "equal",
    "score_range": "fraction_0_to_1",
}


def _as_boxes(value, name: str) -> np.ndarray:
    boxes = np.asarray(value, dtype=np.float64)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"{name} must be an N x 4 XYWH array; got {boxes.shape}")
    return boxes.copy()


def _summary(
    success: np.ndarray, precision: np.ndarray, normalized: np.ndarray
) -> dict:
    return {
        "auc": float(np.mean(success)),
        "precision20": float(precision[20]),
        "norm_precision_auc": float(np.mean(normalized)),
        "norm_precision20": float(normalized[20]),
        "success_curve": success.tolist(),
        "precision_curve": precision.tolist(),
        "normalized_precision_curve": normalized.tolist(),
        "overlap_thresholds": np.linspace(0.0, 1.0, 21).tolist(),
        "center_thresholds": np.arange(51, dtype=np.float64).tolist(),
        "normalized_center_thresholds": (
            np.arange(51, dtype=np.float64) / 100
        ).tolist(),
        "protocol": deepcopy(PROTOCOL),
    }


def score_sequence_webuav(predictions, gt) -> dict:
    """Match MMOT's AUC, P20 and overall NP-AUC on one complete sequence.

    All input rows are scored, including zero-sized GT. For such rows the public
    scorer can count a prediction near the origin toward P20; a zero prediction and
    zero GT can even count toward NP. NaNs compare false against every threshold.
    These behaviors are deliberately retained and disclosed rather than corrected.
    """
    predicted = _as_boxes(predictions, "predictions")
    truth = _as_boxes(gt, "gt")
    if len(predicted) != len(truth):
        raise ValueError(
            f"Prediction/GT length mismatch: {len(predicted)} vs {len(truth)}"
        )
    n = len(truth)
    if n == 0:
        raise ValueError("Cannot score an empty sequence")
    valid_input = np.isfinite(predicted).all(axis=1) & (predicted[:, 2:] > 0).all(
        axis=1
    )
    valid_gt = np.isfinite(truth).all(axis=1) & (truth[:, 2:] > 0).all(axis=1)
    # The author scorer performs this unconditionally, even for degenerate GT.
    predicted[0] = truth[0]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        top_left = np.maximum(predicted[:, :2], truth[:, :2])
        bottom_right = np.minimum(
            predicted[:, :2] + predicted[:, 2:], truth[:, :2] + truth[:, 2:]
        )
        intersection = np.prod(np.maximum(bottom_right - top_left, 0), axis=1)
        union = (
            np.prod(predicted[:, 2:], axis=1)
            + np.prod(truth[:, 2:], axis=1)
            - intersection
        )
        overlaps = np.clip(intersection / (union + np.finfo(float).eps), 0.0, 1.0)
        center_pred = predicted[:, :2] + (predicted[:, 2:] - 1) / 2
        center_gt = truth[:, :2] + (truth[:, 2:] - 1) / 2
        distances = np.sqrt(np.sum(np.power(center_pred - center_gt, 2), axis=-1))
        # Keep the author's order of operations, including the 1e-16 divisor.
        normalized_pred = center_pred / (truth[:, 2:] + 1e-16)
        normalized_gt = center_gt / (truth[:, 2:] + 1e-16)
        normalized_distances = np.sqrt(
            np.sum(np.power(normalized_pred - normalized_gt, 2), axis=-1)
        )

    success = np.mean(
        np.greater(overlaps[:, None], np.linspace(0.0, 1.0, 21)[None, :]), axis=0
    )
    precision = np.mean(
        np.less_equal(distances[:, None], np.arange(51)[None, :]), axis=0
    )
    normalized = np.mean(
        np.less_equal(normalized_distances[:, None], np.arange(51)[None, :] / 100),
        axis=0,
    )
    result = _summary(success, precision, normalized)
    result.update(
        {
            "available": True,
            "num_frames": n,
            "scored_frames": n,
            "valid_gt_frames": int(valid_gt.sum()),
            "invalid_prediction_frames": int((~valid_input).sum()),
        }
    )
    return result


def aggregate_webuav(sequence_scores: Sequence[dict] | Mapping[str, dict]) -> dict:
    """Equal-weight sequence curves, followed by the author's scalar reductions."""
    rows = list(
        sequence_scores.values()
        if isinstance(sequence_scores, Mapping)
        else sequence_scores
    )
    if not rows:
        raise ValueError("Cannot aggregate an empty WebUAV evaluation")
    curves = []
    for key, count in (
        ("success_curve", 21),
        ("precision_curve", 51),
        ("normalized_precision_curve", 51),
    ):
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        if values.shape != (len(rows), count) or not np.isfinite(values).all():
            raise ValueError(f"Invalid {key} dimensions or values")
        if ((values < 0) | (values > 1)).any():
            raise ValueError(f"{key} must contain fractions in [0, 1]")
        curves.append(np.mean(values, axis=0))
    for row in rows:
        if row.get("protocol") != PROTOCOL:
            raise ValueError("Cannot mix WebUAV scoring protocols")
    result = _summary(*curves)
    result.update(
        {
            "available": True,
            "num_sequences": len(rows),
            "num_frames": sum(int(row["num_frames"]) for row in rows),
            "scored_frames": sum(int(row["scored_frames"]) for row in rows),
        }
    )
    return result
