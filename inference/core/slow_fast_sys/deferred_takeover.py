"""Bounded postponement of redundant candidate takeover; no future-frame access."""

from .system import _bbox_iou_xywh


def main_stable(history):
    if len(history) < 5:
        return False
    recent = list(history)[-5:]
    return (
        all(recent[i][0] + 1 == recent[i + 1][0] for i in range(4))
        and min(x[2] for x in recent) >= 0.9
        and min(_bbox_iou_xywh(recent[i][1], recent[i + 1][1]) for i in range(4)) >= 0.7
    )


def redundant_candidate(main_box, candidate_box, stable):
    return stable and _bbox_iou_xywh(main_box, candidate_box) >= 0.8
