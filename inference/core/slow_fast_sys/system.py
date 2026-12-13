from typing import Sequence
import numpy as np


def _bbox_iou_xywh(left, right) -> float:
    """Finite IoU used only for causal fast/slow agreement gating."""

    try:
        ax, ay, aw, ah = [float(value) for value in left[:4]]
        bx, by, bw, bh = [float(value) for value in right[:4]]
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite((ax, ay, aw, ah, bx, by, bw, bh)).all():
        return 0.0
    if min(aw, ah, bw, bh) <= 0.0:
        return 0.0
    intersection = max(0.0, min(ax + aw, bx + bw) - max(ax, bx)) * max(
        0.0, min(ay + ah, by + bh) - max(ay, by)
    )
    return float(intersection / max(aw * ah + bw * bh - intersection, 1e-12))
