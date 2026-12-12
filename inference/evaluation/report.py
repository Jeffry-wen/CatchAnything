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


def evaluate(output, scoring_protocol="auto"):
    output = Path(output)
    metadata = json.loads((output / "dataset_manifest.json").read_text())
    if metadata["dataset"] == "webuav":
        from .report_webuav import evaluate_webuav

        return evaluate_webuav(output, scoring_protocol)
    if scoring_protocol not in ("auto", "mvlm-default", "strict-nl", "webuot-official"):
        raise ValueError("Unknown scoring protocol: " + scoring_protocol)
    is_webuot = metadata["dataset"] == "webuot"
    if scoring_protocol == "webuot-official" and not is_webuot:
        raise ValueError("webuot-official requires the WebUOT test dataset")
    use_webuot = is_webuot and scoring_protocol in ("auto", "webuot-official")
    use_mvlm = (
        scoring_protocol != "strict-nl"
        and metadata["dataset"] != "mgit"
        and not use_webuot
    )
    if use_webuot:
        from .webuot_metrics import (
            PROTOCOL_ID as WEBUOT_PROTOCOL,
            score_sequence_webuot,
            aggregate_webuot,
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
            scoring_only_gt_override=use_mvlm or use_webuot,
            gt_used_for_initialization=False,
        )
        start = row.get("initialization_frame")
        if not (use_mvlm or use_webuot):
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
        if use_webuot:
            scored = score_sequence_webuot(pred, gt[:expected])
        else:
            scorer = score_sequence_mvlm if use_mvlm else score_sequence
            # Both the official WebUOT report and this explicitly requested
            # generic MVLM extension retain original GT without absence masking.
            scoring_visibility = None if is_webuot and use_mvlm else visible[:expected]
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
        {k: v for k, v in aggregate_webuot(available).items() if k in metric_names}
        if use_webuot and available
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
        protocol=WEBUOT_PROTOCOL
        if use_webuot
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
        source_gt_first_frame_override=use_mvlm or use_webuot,
        scoring_first_frame_gt_override=use_mvlm or use_webuot,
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
    if is_webuot:
        result["reported_normalized_precision_metric"] = (
            "norm_precision_auc" if use_webuot else "norm_precision20"
        )
        result["webuot_protocol_note"] = (
            "Official MMOT overall NP is the mean of 51 normalized precision points (0..0.50), not NP@0.20. "
            "Official scoring replaces frame zero only in a scoring copy, keeps all original GT including absent frames, "
            "and ignores absent.txt. norm_precision20 is also reported as an auxiliary metric. "
            "Explicit mvlm-default is a project extension, not a native WebUOT profile in MVLM; "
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
    atomic_json(output / f"metrics.{result['protocol']}.json", result)
    atomic_json(output / "metrics.json", result)
    return result


def export_mgit(output, tracker="CatchAnything"):
    output = Path(output)
    meta = json.loads((output / "dataset_manifest.json").read_text())
    if (
        meta["dataset"] != "mgit"
        or meta["split"] != "test"
        or not meta["full_benchmark"]
    ):
        raise ValueError(
            "MGIT server export requires all 30 test sequences, with all frames"
        )
    language = meta.get("language")
    if language not in ("first-action-static", "story-static"):
        raise ValueError(
            "MGIT export requires an explicit first-action-static or story-static language protocol"
        )
    granularity = "action" if language == "first-action-static" else "story"
    if not tracker or any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
        for c in tracker
    ):
        raise ValueError("Use an alphanumeric tracker name with - or _")
    rows = json.loads((output / "results.json").read_text())
    official = set(
        json.loads((Path(__file__).parent / "splits/mgit_test.json").read_text())
    )
    if (
        len(rows) != 30
        or len(meta["entries"]) != 30
        or {r["sequence"] for r in rows} != official
        or {e["name"] for e in meta["entries"]} != official
    ):
        raise ValueError(
            "Incomplete MGIT run; exactly the official 30 test sequences are required"
        )
    destination = output / (tracker + f"_mgit_tiny_ope_{granularity}_test.zip")
    temporary = destination.with_suffix(".zip.partial")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for entry in meta["entries"]:
            path = prediction_path(output, entry["name"])
            boxes = read_boxes(path)
            seconds = np.loadtxt(path.with_suffix(".time.txt"), ndmin=1)
            if (
                len(boxes) != len(entry["images"])
                or len(seconds) != len(boxes)
                or not np.all(np.isfinite(seconds) & (seconds > 0))
            ):
                raise ValueError("Missing frames or timings: " + entry["name"])
            if not np.isfinite(boxes).all() or (boxes[:, 2:] < 0).any():
                raise ValueError(
                    "MGIT submission contains nonfinite or negative-size predictions: "
                    + entry["name"]
                )
            archive.write(path, f"result/{tracker}_{entry['name']}.txt")
            archive.write(
                path.with_suffix(".time.txt"), f"time/{tracker}_{entry['name']}.txt"
            )
    temporary.replace(destination)
    atomic_json(
        destination.with_suffix(".submission.json"),
        dict(
            benchmark="MGIT",
            version="tiny",
            mechanism="OPE",
            split="test",
            granularity=granularity,
            language_protocol=language,
            task="NL-only",
            gt_used_for_initialization=False,
            first_frame="actual model localization or zero box on failure; never replaced with GT",
            language_updates=False,
            sequences=30,
            frames=sum(len(e["images"]) for e in meta["entries"]),
            archive_sha256=sha256(destination),
            archive_roots=["result", "time"],
            time_definition="per-output wall time including initialization; EOF waiting reported separately",
            official_scores="Official server response required; no submission was performed",
        ),
    )
    return destination
