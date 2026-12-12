"""Periodic source-frame deadlines; relative schedules are offline-evaluation only."""

import math


def next_slow_deadline(
    count, initialization_frame, current_frame, fraction=0.0, interval=200
):
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("fraction must be in [0,1]")
    if interval <= 0:
        raise ValueError("interval must be positive")
    if fraction == 0:
        return (
            initialization_frame
            + ((current_frame - initialization_frame) // interval + 1) * interval
        )
    # Absolute video positions: ceil(k * fraction * length), excluding EOF.
    k = max(1, int(current_frame / (count * fraction)))
    while True:
        deadline = math.ceil(k * count * fraction - 1e-9)
        if deadline > current_frame:
            return min(deadline, count)
        k += 1
