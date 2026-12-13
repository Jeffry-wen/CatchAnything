"""Post-hoc NL scoring. No scoring output is consumed by the tracker."""

import json
from pathlib import Path
import statistics
import zipfile
import numpy as np
from inference.common import atomic_json, sha256
from .data import annotations, verify_annotations, prediction_path, read_boxes
from .metrics import score_sequence
from .mvlm_metrics import PROTOCOL as MVLM_PROTOCOL, score_sequence_mvlm, aggregate_mvlm


def evaluate_webuav(output, scoring_protocol="auto"):
    output = Path(output)
    metadata = json.loads((output / "dataset_manifest.json").read_text())
    if scoring_protocol not in ("auto", "strict-nl", "webuav-official"):
        raise ValueError("Unknown scoring protocol: " + scoring_protocol)
    is_webuav = metadata["dataset"] == "webuav"
    if scoring_protocol == "webuav-official" and not is_webuav:
        raise ValueError("webuav-official requires the WebUAV test dataset")
    use_webuav = is_webuav and scoring_protocol in ("auto", "webuav-official")
    use_mvlm = (
        scoring_protocol != "strict-nl"
        and metadata["dataset"] != "mgit"
        and not use_webuav
    )
    if use_webuav:
        from .webuav_metrics import (
            PROTOCOL_ID as WEBUAV_PROTOCOL,
            score_sequence_webuav,
            aggregate_webuav,
        )
    if scoring_protocol == "mvlm-default" and metadata["dataset"] == "mgit":
        raise ValueError(
            "MVLM uses a different MGIT split/loader; use auto for official MGIT evaluation"
        )
    rows = json.loads((output / "results.json").read_text())
    by_name = {r["sequence"]: r for r in rows}
    if len(by_name) != len(rows) or set(by_name) != {
        e["name"] for e in metadata["entries"]
    }:
        raise ValueError(
            "Missing/duplicate sequence results; incomplete runs cannot be scored"
        )
    per_sequence = []
    for entry in metadata["entries"]:
        verify_annotations(entry)
        row = by_name[entry["name"]]
        prediction_file = prediction_path(output, entry["name"])
        pred = read_boxes(prediction_file)
        expected = (
            min(len(entry["images"]), metadata["max_frames"])
            if metadata["max_frames"]
            else len(entry["images"])
        )
        if len(pred) != expected:
            raise ValueError("Prediction count mismatch: " + entry["name"])
        gt, visible = annotations(entry)
        if gt is None:
            per_sequence.append(dict(sequence=entry["name"], available=False))
            continue
        first_frame_audit = dict(
            raw_prediction=pred[0].tolist(),
            original_gt=gt[0].tolist(),
            prediction_sha256=sha256(prediction_file),
            initialization_frame=row.get("initialization_frame"),
            scoring_only_gt_override=use_mvlm or use_webuav,
            gt_used_for_initialization=False,
        )
        start = row.get("initialization_frame")
        if not (use_mvlm or use_webuav):
            pred[: len(pred) if start is None else start] = np.nan
        if metadata["dataset"] == "mgit":
            from PIL import Image

            with Image.open(entry["images"][0]) as image:
                width, height = image.size
            valid = np.isfinite(pred).all(axis=1) & (pred[:, 2:] > 0).all(axis=1)
            pred[valid, 0] = np.maximum(pred[valid, 0], 0)
            pred[valid, 1] = np.maximum(pred[valid, 1], 0)
            pred[valid, 2] = np.minimum(pred[valid, 2], width - pred[valid, 0])
            pred[valid, 3] = np.minimum(pred[valid, 3], height - pred[valid, 1])
        if use_webuav:
            scored = score_sequence_webuav(pred, gt[:expected])
        else:
            scorer = score_sequence_mvlm if use_mvlm else score_sequence
            # Both the official WebUAV report and this explicitly requested
            # generic MVLM extension retain original GT without absence masking.
            scoring_visibility = None if is_webuav and use_mvlm else visible[:expected]
            scored = scorer(
                pred,
                gt[:expected],
                dataset=metadata["dataset"],
                visible=scoring_visibility,
            )
        if metadata["dataset"] == "mgit":
            scored["protocol"]["prediction_clipping"] = (
                "official first-frame image bounds, preserving invalid predictions"
            )
        per_sequence.append(
            dict(
                sequence=entry["name"],
                available=scored.get("available", True),
                first_frame_audit=first_frame_audit,
                metrics=scored,
            )
        )
    available = [r["metrics"] for r in per_sequence if r["available"]]
    all_scored = len(available) == len(rows)
    metric_names = (
        "auc",
        "precision20",
        "norm_precision20",
        "precision20_strict",
        "np_mgit_inside",
        "aux_norm_precision20",
        "norm_precision_auc",
    )
    means = (
        {k: v for k, v in aggregate_webuav(available).items() if k in metric_names}
        if use_webuav and available
        else aggregate_mvlm(available)
        if use_mvlm and available
        else {
            k: statistics.mean(r[k] for r in available)
            for k in metric_names
            if available and all(k in r for r in available)
        }
    )
    frames = sum(r["processed_frames"] for r in rows)
    stream_frames = sum(r.get("stream_processed_frames", 0) for r in rows)
    stream_seconds = sum(r.get("stream_seconds", 0) for r in rows)
    total_seconds = sum(
        r.get("stream_seconds", 0)
        + r["initial_seconds"]
        + r.get("eof_drain_seconds", 0)
        for r in rows
    )
    result = dict(
        dataset=metadata["dataset"],
        split=metadata["split"],
        task="NL-only",
        protocol=WEBUAV_PROTOCOL
        if use_webuav
        else MVLM_PROTOCOL
        if use_mvlm
        else (
            "mgit-nl-local-v1" if metadata["dataset"] == "mgit" else "strict-nl-ope-v1"
        ),
        requested_scoring_protocol=scoring_protocol,
        inference_protocol="NL-only; actual image-and-language initialization",
        gt_used_for_initialization=False,
        gt_used_for_resets=False,
        score_status="available"
        if all_scored
        else (
            "official_server_required"
            if metadata["dataset"] == "mgit" and metadata["split"] == "test"
            else "incomplete_scores"
        ),
        source_gt_first_frame_override=use_mvlm or use_webuav,
        scoring_first_frame_gt_override=use_mvlm or use_webuav,
        raw_prediction_files_modified=False,
        sequences=len(rows),
        frames=frames,
        full_benchmark=metadata["full_benchmark"],
        scored_sequences=len(available),
        metrics=means if all_scored else None,
        stream_fps=stream_frames / stream_seconds if stream_seconds else None,
        including_initialization_and_eof_fps=frames / total_seconds
        if total_seconds
        else None,
        initialization_failures=sum(r["initialization_frame"] is None for r in rows),
        dropped_frames=sum(r["dropped_frames"] for r in rows),
        per_sequence=per_sequence,
    )
    if use_mvlm:
        result["scoring_note"] = (
            "Original GT, first-frame replacement and invalid-GT NP handling follow "
            "MVLM 4186c8f defaults. These scoring operations never initialize or reset the tracker."
        )
    if is_webuav:
        result["reported_normalized_precision_metric"] = (
            "norm_precision_auc" if use_webuav else "norm_precision20"
        )
        result["webuav_protocol_note"] = (
            "Official MMOT overall NP is the mean of 51 normalized precision points (0..0.50), not NP@0.20. "
            "Official scoring replaces frame zero only in a scoring copy, keeps all original GT including absent frames, "
            "and ignores absent.txt. norm_precision20 is also reported as an auxiliary metric. "
            "MVLM-default is not supported for WebUAV; "
            "strict-nl retains actual first-frame predictions and treats absence as failure."
        )
    if metadata["dataset"] == "mgit":
        result["language_protocol"] = metadata.get("language")
        result["official_test_scores"] = (
            "Only the official server response is an official test score"
        )
        if all_scored:
            values = [m["np_mgit_inside"] for m in available]
            nonzero = sum(v != 0 for v in values)
            result["official_toolkit_compat_np_nonzero_denominator"] = (
                sum(values) / nonzero if nonzero else None
            )
            result["np_note"] = (
                "Main np_mgit_inside averages all sequences; official toolkit excludes zero-NP sequences"
            )
    if metadata["dataset"] == "tnllt":
        from .tnllt_metrics import export_official

        official = export_official(output, metadata)
        result["tnllt_official_auxiliary"] = dict(
            protocol=official["protocol"], metrics=official["metrics"]
        )
        result["tnllt_protocol_note"] = (
            "Unified MVLM uses LaSOT visibility rules as an explicit extension; pinned MVLM has no native TNLLT profile. Official MATLAB-compatible scores are saved separately."
        )
    times = np.concatenate(
        [
            np.loadtxt(
                prediction_path(output, e["name"]).with_suffix(".time.txt"), ndmin=1
            )
            for e in metadata["entries"]
        ]
    )
    if len(times) != frames or not np.isfinite(times).all() or (times <= 0).any():
        raise ValueError("Incomplete/invalid per-frame timings")
    atomic_json(
        output / "latency.json",
        dict(
            p95_ms=float(np.percentile(times, 95) * 1000),
            p99_ms=float(np.percentile(times, 99) * 1000),
            timing="per-output wall interval including initialization, excluding EOF drain",
        ),
    )
    atomic_json(output / f"metrics.{result['protocol']}.json", result)
    atomic_json(output / "metrics.json", result)
    return result
