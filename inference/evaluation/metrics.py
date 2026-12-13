"""Explicit language-only OPE metrics; GT is never an initialization input.

Scores and curves are fractions in [0, 1]. AUC is the arithmetic mean of the
sampled success curve, not mean IoU or a trapezoidal integral. The optional
legacy first-frame override is scoring-only and is always disclosed.
"""

from __future__ import annotations

import numpy as np


def _boxes(value: np.ndarray, name: str) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 2 or value.shape[1] != 4:
        raise ValueError(
            f"{name} must be an N x 4 array of XYWH boxes; got {value.shape}"
        )
    return value.copy()


def score_sequence(
    predictions: np.ndarray,
    gt: np.ndarray,
    dataset: str,
    visible: np.ndarray | None = None,
    *,
    paper_compat_first_frame: bool = False,
) -> dict:
    """Score all original frames without resetting or repairing predictions.

    LaSOT visibility failures remain in the full-frame denominator. MGIT uses
    only valid, visible frames, following its official absent/shotcut protocol;
    its NP is center-inside-GT, not normalized Euclidean distance. Input boxes
    are already in a common XYWH coordinate convention. No origin translation
    or image-boundary clipping is performed here; any clipping in a benchmark
    exporter must be declared in that export's protocol metadata.
    """
    predicted = _boxes(predictions, "predictions")
    truth = _boxes(gt, "gt")
    if len(predicted) != len(truth):
        raise ValueError(
            f"Prediction/GT length mismatch: {len(predicted)} vs {len(truth)}"
        )
    n = len(truth)
    if n == 0:
        raise ValueError("Cannot score an empty sequence")
    if visible is None:
        visibility = np.ones(n, dtype=bool)
    else:
        labels = np.asarray(visible)
        if labels.shape != (n,) or not np.isin(labels, (0, 1, False, True)).all():
            raise ValueError(f"visible must contain {n} binary frame labels")
        visibility = labels.astype(bool)
    is_mgit = str(dataset).lower().replace("-", "_") == "mgit"
    valid_gt = np.isfinite(truth).all(axis=1) & (truth[:, 2:] > 0).all(axis=1)
    input_valid_pred = np.isfinite(predicted).all(axis=1) & (predicted[:, 2:] > 0).all(
        axis=1
    )
    if paper_compat_first_frame and valid_gt[0]:
        predicted[0] = truth[0]
    valid_pred = np.isfinite(predicted).all(axis=1) & (predicted[:, 2:] > 0).all(axis=1)
    active_gt = valid_gt & visibility
    valid_pair = active_gt & valid_pred
    denominator_mask = active_gt if is_mgit else np.ones(n, dtype=bool)
    denominator = int(denominator_mask.sum())

    overlaps = np.zeros(n, dtype=np.float64)
    distances = np.full(n, np.inf, dtype=np.float64)
    normalized_distances = np.full(n, np.inf, dtype=np.float64)
    inside = np.zeros(n, dtype=bool)
    if valid_pair.any():
        p, g = predicted[valid_pair], truth[valid_pair]
        # Benchmark inclusive-pixel XYWH formula; no extra +1 to area widths.
        top_left = np.maximum(p[:, :2], g[:, :2])
        bottom_right = np.minimum(p[:, :2] + p[:, 2:] - 1.0, g[:, :2] + g[:, 2:] - 1.0)
        intersection = np.maximum(bottom_right - top_left + 1.0, 0.0).prod(axis=1)
        union = p[:, 2:].prod(axis=1) + g[:, 2:].prod(axis=1) - intersection
        overlaps[valid_pair] = np.clip(intersection / union, 0.0, 1.0)
        pred_center = p[:, :2] + (p[:, 2:] - 1.0) / 2.0
        gt_center = g[:, :2] + (g[:, 2:] - 1.0) / 2.0
        delta = pred_center - gt_center
        distances[valid_pair] = np.linalg.norm(delta, axis=1)
        normalized_distances[valid_pair] = np.linalg.norm(delta / g[:, 2:], axis=1)
        # MGIT's exact published inside definition has asymmetric boundaries:
        # lower is strict, upper is inclusive, upper=GT xy+wh (not xy+wh-1).
        inside[valid_pair] = (
            (pred_center > g[:, :2]) & (pred_center <= g[:, :2] + g[:, 2:])
        ).all(axis=1)

    overlap_thresholds = np.arange(101 if is_mgit else 21, dtype=np.float64)
    overlap_thresholds /= 100.0 if is_mgit else 20.0
    center_thresholds = np.arange(51, dtype=np.float64)
    norm_thresholds = center_thresholds / 100.0
    result = {
        "available": denominator > 0,
        "num_frames": n,
        "scored_frames": denominator,
        "valid_gt_frames": int(valid_gt.sum()),
        "visible_valid_gt_frames": int(active_gt.sum()),
        "invalid_prediction_frames": int((~input_valid_pred).sum()),
        "protocol": {
            "name": "mgit_nl_strict" if is_mgit else "nl_ope_strict",
            "first_frame_gt_override": bool(paper_compat_first_frame),
            "invalid_prediction_forward_fill": False,
            "denominator": "valid_visible_frames" if is_mgit else "all_frames",
            "overlap_comparison": ">",
            "overlap_bins": len(overlap_thresholds),
            "precision_comparison": "<" if is_mgit else "<=",
            "normalized_precision_definition": "center_inside_gt"
            if is_mgit
            else "normalized_center_error_le_0.20",
            "sequence_weighting": "equal",
            "xywh_origin_translation": 0,
            "prediction_clipping": False,
        },
        "overlap_thresholds": overlap_thresholds.tolist(),
        "center_thresholds": center_thresholds.tolist(),
        "normalized_center_thresholds": norm_thresholds.tolist(),
    }
    if paper_compat_first_frame:
        result["protocol"]["name"] += "_first_frame_override"
    if denominator == 0:
        result.update(
            {
                "auc": None,
                "success_curve": [],
                "precision_curve": [],
                "normalized_precision_curve": [],
                "precision20_strict": None,
                "np_mgit_inside": None,
                "aux_norm_precision20": None,
            }
        )
        return result

    o = overlaps[denominator_mask]
    d = distances[denominator_mask]
    nd = normalized_distances[denominator_mask]
    success = (o[:, None] > overlap_thresholds[None, :]).sum(axis=0) / denominator
    center_success = (
        (d[:, None] < center_thresholds[None, :])
        if is_mgit
        else (d[:, None] <= center_thresholds[None, :])
    ).sum(axis=0) / denominator
    norm_success = (nd[:, None] <= norm_thresholds[None, :]).sum(axis=0) / denominator
    result.update(
        {
            "auc": float(success.mean()),
            "success_curve": success.tolist(),
            "precision_curve": center_success.tolist(),
            "normalized_precision_curve": norm_success.tolist(),
        }
    )
    if is_mgit:
        result.update(
            {
                "precision20_strict": float(center_success[20]),
                "np_mgit_inside": float(inside[denominator_mask].sum() / denominator),
                "aux_norm_precision20": float(norm_success[20]),
            }
        )
    else:
        result.update(
            {
                "precision20": float(center_success[20]),
                "norm_precision20": float(norm_success[20]),
            }
        )
    return result
