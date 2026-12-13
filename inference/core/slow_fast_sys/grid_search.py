"""Overlapping 3x3 candidate search centered on the current main box."""

import math


def grid_regions(
    box, image_size, area_factor=5.0, min_object_size=10.0, stride_fraction=0.5
):
    """Center, four axial neighbors, then diagonals; configurable window center spacing.

    Clamp centers to the image, preserving object scale, and remove duplicates.
    Before boundary clamping, union width is (1 + 2 * stride_fraction) windows.
    """
    if not math.isfinite(stride_fraction) or not 0 < stride_fraction <= 1:
        raise ValueError("grid stride fraction must be in (0, 1]")
    x, y, w, h = box
    image_w, image_h = image_size
    sw, sh = max(w, min_object_size), max(h, min_object_size)
    context = (area_factor - 1) * (sw + sh) / 2
    side = math.sqrt((sw + context) * (sh + context))
    step = side * stride_fraction
    cx, cy = x + w / 2, y + h / 2
    order = [
        ("center", 0, 0),
        ("left", -1, 0),
        ("right", 1, 0),
        ("up", 0, -1),
        ("down", 0, 1),
        ("upper_left", -1, -1),
        ("upper_right", 1, -1),
        ("lower_left", -1, 1),
        ("lower_right", 1, 1),
    ]
    regions, seen = [], set()
    for name, dx, dy in order:
        center_x = min(max(cx + dx * step, 0.0), float(image_w))
        center_y = min(max(cy + dy * step, 0.0), float(image_h))
        region = [center_x - w / 2, center_y - h / 2, w, h]
        key = tuple(round(v, 6) for v in region)
        if key not in seen:
            seen.add(key)
            regions.append((name, region))
    return regions


def stop_grid_search(confidence, main_confidence):
    return (
        math.isfinite(confidence) and confidence > 0.8 and confidence > main_confidence
    )


GRID_SELECTIONS = (
    "legacy_early",
    "max",
    "absolute",
    "relative",
    "both",
    "margin",
    "anchor",
)


def grid_candidate_acceptable(box, confidence, main_confidence, policy):
    """All full-scan policies choose the highest score first, then decide takeover.

    Margin and anchor use a fixed .03 score advantage. Anchor verification itself
    is performed by the runtime only after this inexpensive score gate passes.
    """
    if policy not in GRID_SELECTIONS:
        raise ValueError(policy)
    valid = (
        len(box) == 4
        and all(math.isfinite(x) for x in box)
        and min(box[2:]) > 0
        and math.isfinite(confidence)
    )
    if not valid:
        return False
    if policy == "max":
        return True
    if policy == "absolute":
        return confidence > 0.8
    if policy == "relative":
        return confidence > main_confidence
    if policy == "both":
        return confidence > 0.8 and confidence > main_confidence
    if policy in ("margin", "anchor"):
        return confidence > 0.8 and confidence > main_confidence + 0.03
    return confidence >= 0.8 and confidence >= main_confidence - 0.05
