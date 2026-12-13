"""Lossless numeric aggregation of raw tracking text outputs, never scorer repairs."""

import json
import os
from pathlib import Path
import numpy as np
from inference.common import sha256
from .data import read_boxes, prediction_path, annotations, verify_annotations


def export_result(output):
    output = Path(output)
    meta = json.loads((output / "dataset_manifest.json").read_text())
    rows = json.loads((output / "results.json").read_text())
    by_name = {r["sequence"]: r for r in rows}
    if len(by_name) != len(rows) or set(by_name) != {
        e["name"] for e in meta["entries"]
    }:
        raise ValueError("Cannot bundle incomplete/duplicate sequence results")
    report = (
        json.loads((output / "metrics.json").read_text())
        if (output / "metrics.json").exists()
        else None
    )
    scored = (
        {s["sequence"]: s for s in report.get("per_sequence", [])} if report else {}
    )
    bundle = dict(
        schema_version="tracking-raw-results-v1",
        dataset=meta["dataset"],
        split=meta["split"],
        full_benchmark=meta["full_benchmark"],
        bbox_format="xywh",
        frame_index_base=0,
        raw_predictions=True,
        first_frame_gt_replaced=False,
        gt_used_for_initialization=False,
        scoring_protocol=report.get("protocol") if report else None,
        metrics={k: v for k, v in report.items() if k != "per_sequence"}
        if report
        else None,
        sequences=[],
    )
    for filename, key in [
        ("arguments.json", "arguments"),
        ("model_identity.json", "model_identity"),
    ]:
        if (output / filename).exists():
            bundle[key] = json.loads((output / filename).read_text())

    def numeric(array):
        if array is None:
            return None
        return np.where(np.isfinite(array), array, None).tolist()

    for entry in meta["entries"]:
        verify_annotations(entry)
        name = entry["name"]
        row = by_name[name]
        p = prediction_path(output, name)
        pred = read_boxes(p)
        n = row["processed_frames"]
        expected = (
            min(len(entry["images"]), meta["max_frames"])
            if meta["max_frames"]
            else len(entry["images"])
        )
        t = p.with_suffix(".time.txt")
        times = np.atleast_1d(np.loadtxt(t))
        if (
            len(pred) != n
            or n != expected
            or times.shape != (n,)
            or not np.all(np.isfinite(times) & (times > 0))
        ):
            raise ValueError("Prediction/frame/time alignment error: " + name)
        gt, visible = annotations(entry)
        prefix = p.name.removesuffix(".boxes.txt")
        bundle["sequences"].append(
            dict(
                name=name,
                language=entry["language"],
                frame_paths=entry["images"][:n],
                predictions_xywh=numeric(pred),
                groundtruth_xywh=numeric(gt[:n]) if gt is not None else None,
                visible=visible[:n].tolist() if visible is not None else None,
                frame_seconds=times.tolist(),
                summary=row,
                scoring=scored.get(name),
                source_files={
                    suffix: os.path.relpath(p.parent / (prefix + suffix), output)
                    for suffix in (
                        ".boxes.txt",
                        ".boxes.time.txt",
                        ".events.jsonl",
                        ".initialization.jsonl",
                    )
                },
                prediction_sha256=sha256(p),
            )
        )
    target = output / "result.json"
    temporary = target.with_suffix(".json.tmp")
    with temporary.open("w") as f:
        json.dump(bundle, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    temporary.replace(target)
    return target
