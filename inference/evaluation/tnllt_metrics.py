"""Auxiliary literal TNLLT MATLAB toolkit scoring, commit fccc2c7.

This is separate from the user's unified MVLM profile. The official toolkit
marks ANY GT component <=0 invalid, yet gives its center error -1; that odd
precision behavior is retained only in this explicitly labelled report.
"""

import numpy as np

PROTOCOL = "tnllt-official-fccc2c7-v1"


def score_sequence_tnllt(predictions, gt, visible):
    p = np.array(predictions, dtype=float, copy=True)
    g = np.asarray(gt, dtype=float)
    v = np.asarray(visible, dtype=bool)
    if (
        p.shape != g.shape
        or p.ndim != 2
        or p.shape[1] != 4
        or not len(p)
        or v.shape != (len(p),)
    ):
        raise ValueError("TNLLT frame/box mismatch")
    n = len(g)
    for i in range(1, n):
        if (np.isnan(p[i]).any() or (p[i, 2:] <= 0).any()) and not np.isnan(g[i]).any():
            p[i] = p[i - 1]
    p[0] = g[0]
    p = p[v]
    g = g[v]
    pc = p[:, :2] + (p[:, 2:] - 1) / 2
    gc = g[:, :2] + (g[:, 2:] - 1) / 2
    center = np.linalg.norm(pc - gc, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        norm = np.linalg.norm(pc / g[:, 2:] - gc / g[:, 2:], axis=1)
    valid = (g > 0).all(1)
    overlap = np.full(len(g), -1.0)
    a = p[valid]
    b = g[valid]
    wh = np.maximum(
        0,
        np.minimum(a[:, :2] + a[:, 2:] - 1, b[:, :2] + b[:, 2:] - 1)
        - np.maximum(a[:, :2], b[:, :2])
        + 1,
    )
    inter = wh.prod(1)
    overlap[valid] = inter / (a[:, 2:].prod(1) + b[:, 2:].prod(1) - inter)
    center[~valid] = -1
    norm[~valid] = -1
    success = (overlap[:, None] > np.arange(21) * 0.05).sum(0) / (
        n + np.finfo(float).eps
    )
    precision = (center[:, None] <= np.arange(51)).sum(0) / (n + np.finfo(float).eps)
    normalized = (norm[:, None] <= np.arange(51) / 100).sum(0) / (
        n + np.finfo(float).eps
    )
    return dict(
        auc=float(success.mean()),
        precision20=float(precision[20]),
        norm_precision20=float(normalized[20]),
        success_curve=success.tolist(),
        precision_curve=precision.tolist(),
        normalized_precision_curve=normalized.tolist(),
        frames=n,
        visible_frames=int(v.sum()),
        nonpositive_visible_gt_components=int((~valid).sum()),
    )


def export_official(output, metadata):
    from pathlib import Path
    from .data import annotations, read_boxes, prediction_path
    from inference.common import atomic_json

    rows = []
    for e in metadata["entries"]:
        pred = read_boxes(prediction_path(output, e["name"]))
        g, v = annotations(e)
        n = len(pred)
        rows.append(
            dict(sequence=e["name"], metrics=score_sequence_tnllt(pred, g[:n], v[:n]))
        )
    report = dict(
        protocol=PROTOCOL,
        source_commit="fccc2c79097a8f9745ff81a2a752157047fc172d",
        scope="Auxiliary official MATLAB arithmetic translation; main metrics.json retains unified MVLM profile",
        metrics={
            k: float(np.mean([r["metrics"][k] for r in rows]))
            for k in ("auc", "precision20", "norm_precision20")
        },
        per_sequence=rows,
        first_frame_override="scoring copy only",
        denominator="all original frames including absent",
        absent_label_semantics="1=visible, 0=absent",
    )
    atomic_json(Path(output) / ("metrics." + PROTOCOL + ".json"), report)
    return report
