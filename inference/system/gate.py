"""Model-independent, causal mean-confidence gate."""

from collections import deque
import math


class MeanConfidenceGate:
    def __init__(self, threshold, window=50):
        if not math.isfinite(threshold) or not 0 < threshold < 1:
            raise ValueError("Mean-confidence threshold must be in (0, 1)")
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise ValueError("Window must be a positive integer")
        self.threshold = float(threshold)
        self.window = window
        self.samples = deque(maxlen=window)

    def observe(self, frame, confidence):
        if self.samples and frame <= self.samples[-1][0]:
            raise ValueError("Observe each main frame once, in increasing order")
        self.samples.append((int(frame), float(confidence)))
        full = len(self.samples) == self.window
        contiguous = (
            full and self.samples[-1][0] - self.samples[0][0] == self.window - 1
        )
        finite = all(math.isfinite(score) for _, score in self.samples)
        ready = contiguous and finite
        mean = (
            math.fsum(score for _, score in self.samples) / self.window
            if ready
            else None
        )
        allowed = ready and mean < self.threshold
        return dict(
            policy="main_mean_window",
            window_frames=self.window,
            samples=len(self.samples),
            start_frame=self.samples[0][0],
            end_frame=int(frame),
            ready=ready,
            mean_confidence=mean,
            threshold=self.threshold,
            allowed=allowed,
            reason="below_mean_threshold"
            if allowed
            else "main_mean_not_below_threshold"
            if ready
            else "mean_window_not_ready",
        )
