"""Causal veto for a startup candidate conflicting with a confident main track."""

from collections import deque
import math
from inference.system.startup_consensus import box_iou, valid_box


class StartupConflictGuard:
    def __init__(
        self, window=10, min_samples=5, confidence_threshold=0.8, conflict_iou=0.5
    ):
        self.samples = deque(maxlen=window)
        self.min_samples = min_samples
        self.confidence_threshold = confidence_threshold
        self.conflict_iou = conflict_iou

    def observe(self, frame, confidence):
        self.samples.append((frame, float(confidence)))

    def evaluate(self, main_box, candidate_box):
        ready = (
            len(self.samples) >= self.min_samples
            and self.samples[-1][0] - self.samples[0][0] == len(self.samples) - 1
            and all(math.isfinite(s) for _, s in self.samples)
        )
        mean = (
            math.fsum(s for _, s in self.samples) / len(self.samples) if ready else None
        )
        overlap = box_iou(main_box, candidate_box)
        veto = (
            ready
            and valid_box(main_box)
            and mean >= self.confidence_threshold
            and overlap < self.conflict_iou
        )
        return dict(
            policy="startup_confident_main_conflict_v1",
            veto=bool(veto),
            ready=ready,
            samples=len(self.samples),
            mean_confidence=mean,
            confidence_threshold=self.confidence_threshold,
            main_candidate_iou=overlap,
            conflict_iou=self.conflict_iou,
            reason="confident_main_conflict" if veto else "no_confident_main_conflict",
        )
