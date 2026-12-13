"""Scoring-only compatibility with MVLM 4186c8f, using ORIGINAL annotations.

Reference: lib/test/analysis/{extract_results,plot_results}.py at
https://github.com/inha-vllab/MVLM/tree/4186c8fd171494bf4e9fd433fbbf5fa2ad9238a8

The reference's first-frame override and invalid-GT NP behavior are intentional
compatibility choices here. Never pass repaired/scored boxes back to inference.
"""

from __future__ import annotations

import numpy as np

REFERENCE_COMMIT = "4186c8fd171494bf4e9fd433fbbf5fa2ad9238a8"
PROTOCOL = "mvlm-default-4186c8f-v1"
DATASET_NAMES = {
    "tnl2k": "tnl2k",
    "lasot": "lasot",
    "lasot-ext": "lasot",
    "otb99-lang": "otb99_lang",
    "tnllt": "lasot",
    "webuot": "tnl2k",
}


def score_sequence_mvlm(predictions, gt, dataset, visible=None):
    """Reproduce the public default error/curve calculation on copied tensors.

    LaSOT-ext explicitly adopts LaSOT visibility rules: the pinned MVLM release
    has no extension loader. MGIT is deliberately excluded: its published
    loader/split differs from our tiny MGIT official-server evaluation.
    """
    import torch

    source_dataset = str(dataset).lower().replace("_", "-")
    if source_dataset not in DATASET_NAMES:
        raise ValueError(
            f"MVLM profile is not defined for {dataset}; MGIT uses its official protocol"
        )
    scorer_dataset = DATASET_NAMES[source_dataset]
    raw = np.asarray(predictions, dtype=np.float64)
    truth = np.asarray(gt, dtype=np.float64)
    if (
        raw.ndim != 2
        or raw.shape[1] != 4
        or truth.ndim != 2
        or truth.shape[1] != 4
        or not len(truth)
    ):
        raise ValueError("Prediction and GT must be nonempty N x 4 XYWH arrays")
    # The benchmark runner requires complete outputs; reject missing frames
    # instead of silently manufacturing a different input to the public scorer.
    if len(raw) != len(truth):
        raise ValueError(
            "Prediction/GT length mismatch: complete frame output is required"
        )
    predicted = torch.tensor(raw, dtype=torch.float64)
    target = torch.tensor(truth, dtype=torch.float64)
    visibility = None
    if visible is not None:
        labels = np.asarray(visible)
        if (
            labels.shape != (len(truth),)
            or not np.isin(labels, [0, 1, False, True]).all()
        ):
            raise ValueError("Visibility must be one binary label per frame")
        visibility = torch.tensor(labels, dtype=torch.bool)
    if scorer_dataset == "lasot" and visibility is None:
        visibility = torch.ones(len(truth), dtype=torch.bool)
    if torch.isnan(predicted).any() or (predicted[:, 2:] < 0).any():
        raise ValueError("MVLM default rejects NaN or negative-size predictions")
    if torch.isnan(target).any():
        raise ValueError("MVLM default rejects NaN annotations")

    # Order matters: repair against the RAW previous box before overriding row 0.
    zero = (predicted[:, 2:] == 0).any(dim=1)
    if zero.any():
        for index in torch.nonzero(zero, as_tuple=False).flatten().tolist():
            if index > 0 and not torch.isnan(target[index]).any():
                predicted[index] = predicted[index - 1]
    predicted[0] = target[0]
    valid = (target[:, 2:] > 0).all(dim=1)
    if visibility is not None:
        valid &= visibility

    pcenter = predicted[:, :2] + 0.5 * (predicted[:, 2:] - 1.0)
    gcenter = target[:, :2] + 0.5 * (target[:, 2:] - 1.0)
    center_error = ((pcenter - gcenter) ** 2).sum(1).sqrt()
    # Keep separate divisions: algebraic simplification changes float boundaries.
    norm_error = (
        ((pcenter / target[:, 2:] - gcenter / target[:, 2:]) ** 2).sum(1).sqrt()
    )
    top_left = torch.maximum(predicted[:, :2], target[:, :2])
    bottom_right = torch.minimum(
        predicted[:, :2] + predicted[:, 2:] - 1.0, target[:, :2] + target[:, 2:] - 1.0
    )
    intersection = (bottom_right - top_left + 1.0).clamp(min=0).prod(1)
    overlap = intersection / (
        predicted[:, 2:].prod(1) + target[:, 2:].prod(1) - intersection
    )
    center_error[~valid] = float("inf")
    norm_error[~valid] = -1.0
    overlap[~valid] = -1.0
    if scorer_dataset == "lasot":
        norm_error[~visibility] = float("inf")
        center_error[~visibility] = float("inf")
    if torch.isnan(overlap).any():
        raise ValueError("MVLM default rejects NaN calculated overlaps")

    overlap_thresholds = torch.arange(0.0, 1.05, 0.05, dtype=torch.float64)
    center_thresholds = torch.arange(0, 51, dtype=torch.float64)
    norm_thresholds = center_thresholds / 100.0
    success = (overlap[:, None] > overlap_thresholds).sum(0).float() / len(target)
    precision = (center_error[:, None] <= center_thresholds).sum(0).float() / len(
        target
    )
    normalized = (norm_error[:, None] <= norm_thresholds).sum(0).float() / len(target)
    return dict(
        available=True,
        num_frames=len(target),
        scored_frames=len(target),
        valid_gt_frames=int((target[:, 2:] > 0).all(1).sum()),
        visible_valid_gt_frames=int(valid.sum()),
        invalid_prediction_frames=int(
            (~(np.isfinite(raw).all(1) & (raw[:, 2:] > 0).all(1))).sum()
        ),
        auc=float(success.mean()),
        precision20=float(precision[20]),
        norm_precision20=float(normalized[20]),
        success_curve=success.tolist(),
        precision_curve=precision.tolist(),
        normalized_precision_curve=normalized.tolist(),
        overlap_thresholds=overlap_thresholds.tolist(),
        center_thresholds=center_thresholds.tolist(),
        normalized_center_thresholds=norm_thresholds.tolist(),
        protocol=dict(
            name=PROTOCOL,
            source_dataset=source_dataset,
            scorer_dataset=scorer_dataset,
            reference_commit=REFERENCE_COMMIT,
            first_frame_gt_override=True,
            gt_used_for_initialization=False,
            annotation_source="original dataset GT",
            invalid_prediction_forward_fill="zero-size only, before first-frame override",
            invalid_gt_normalized_error=-1.0,
            exclude_invalid_frames=False,
            denominator="all_frames",
            overlap_comparison=">",
            overlap_bins=21,
            precision_comparison="<=",
            normalized_precision_definition="normalized_center_error_le_0.20",
            sequence_weighting="equal",
            curve_dtype="float32",
            prediction_clipping=False,
            compatibility_scope=(
                "LaSOT rules applied to extension; no native MVLM extension loader"
                if source_dataset == "lasot-ext"
                else "Explicit generic MVLM extension to WebUOT original GT; no native MVLM WebUOT profile; absence flags ignored"
                if source_dataset == "webuot"
                else "pinned MVLM default scoring"
            ),
            complete_prediction_files_required=True,
        ),
    )


def aggregate_mvlm(scores):
    """Match plot_results float32 curve averaging, including percent reduction."""
    import torch

    success = (
        torch.tensor([s["success_curve"] for s in scores], dtype=torch.float32).mean(0)
        * 100.0
    )
    precision = (
        torch.tensor([s["precision_curve"] for s in scores], dtype=torch.float32).mean(
            0
        )
        * 100.0
    )
    normalized = (
        torch.tensor(
            [s["normalized_precision_curve"] for s in scores], dtype=torch.float32
        ).mean(0)
        * 100.0
    )
    return dict(
        auc=float(success.mean()) / 100.0,
        precision20=float(precision[20]) / 100.0,
        norm_precision20=float(normalized[20]) / 100.0,
    )
