"""Bounded, causal confidence-gated coverage memory. No GT or image models.

Features must be pooled from the SAME LoRAT forward as the supplied box.
No anchor search feature is fabricated: initialization does not run search.
"""

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class MemoryObservation:
    frame_idx: int
    bbox_xywh: tuple
    confidence: float
    feature: Optional[np.ndarray]
    epoch: int
    image_path: str = ""
    memory_score: float = 1.0


class HierarchicalMemoryBank:
    POLICY_REVISION = "confidence_coverage"

    def __init__(
        self,
        threshold=0.8,
        window=3,
        interval=10,
        capacity=12,
        margin=0.01,
        fill_empty=True,
    ):
        if not 0 <= threshold <= 1 or min(window, interval, capacity) < 1 or margin < 0:
            raise ValueError("Invalid memory configuration")
        self.threshold, self.window = threshold, window
        self.interval, self.margin = interval, margin
        self.fill_empty = bool(fill_empty)
        self.references = deque(maxlen=capacity)
        self.confidences = deque(maxlen=window)
        self.items = [None] * 6
        self.epoch = 0
        self.last_seen = self.last_insert = -1

    def initialize(self, bbox_xywh, image_path="", anchor_score=1.0, frame_idx=0):
        if self.items[0] is not None:
            raise RuntimeError("Initialize only once")
        if not self.valid_box(bbox_xywh):
            raise ValueError("Invalid anchor box")
        if int(frame_idx) != frame_idx or frame_idx < 0:
            raise ValueError("Invalid initialization frame")
        frame_idx = int(frame_idx)
        self.items[0] = MemoryObservation(
            frame_idx,
            tuple(bbox_xywh),
            anchor_score,
            None,
            0,
            str(image_path),
            anchor_score,
        )
        self.last_seen = self.last_insert = frame_idx

    @staticmethod
    def valid_box(box):
        b = np.asarray(box)
        return b.shape == (4,) and np.isfinite(b).all() and (b[2:] > 0).all()

    def reset(self):
        """Call on accepted template reset; never admit its artificial score=1."""
        self.epoch += 1
        self.items[3:] = [None] * 3
        self.references.clear()
        self.confidences.clear()

    def slots(self):
        return list(self.items)

    def frames(self):
        return [x.frame_idx if x else None for x in self.items]

    def _coverage(self, items, references):
        features = [
            x.feature
            for x in items
            if x is not None and x.epoch == self.epoch and x.feature is not None
        ]
        if not features:
            return 0.0
        sims = np.clip((references @ np.stack(features).T + 1) * 0.5, 0, 1)
        return float(sims.max(axis=1).mean())

    def _promote(self, candidate):
        # Initialization is not replacement: accept a qualified M4 evictee
        # into a truly empty long slot, even before reference history exists.
        # Occupied old-template slots are NOT empty and still need coverage.
        if self.fill_empty:
            for k in (1, 2):
                if self.items[k] is None:
                    self.items[k] = candidate
                    self.references.append(candidate.feature)
                    return k, 0.0
        selected, gain = None, 0.0
        if self.references:
            refs = np.stack(self.references)
            old = self._coverage(self.items[:3], refs)
            # Fill empty/old-template slots first; do not remove a comparable
            # representative while an obsolete slot remains available.
            stale = [
                k
                for k in (1, 2)
                if self.items[k] is None or self.items[k].epoch != self.epoch
            ]
            choices = stale[:1] if stale else [1, 2]
            for k in choices:
                trial = self.items[:3].copy()
                trial[k] = candidate
                improvement = self._coverage(trial, refs) - old
                if improvement > max(self.margin, gain):
                    selected, gain = k, improvement
            if selected is not None:
                self.items[selected] = candidate
        # Candidate cannot vote for itself during this decision.
        self.references.append(candidate.feature)
        return selected, gain

    def update(self, frame_idx, bbox_xywh, confidence, feature, image_path=""):
        """feature may be a zero-arg lazy callable, invoked only on admission.

        Caller must pass every fast frame; gaps break the consecutive window.
        Caller validates intersection with actual image boundaries.
        """
        if self.items[0] is None:
            raise RuntimeError("Initialize first")
        if frame_idx <= self.last_seen:
            raise ValueError("Frames must be strictly increasing")
        if frame_idx != self.last_seen + 1:
            self.confidences.clear()
        self.last_seen = frame_idx
        valid = (
            self.valid_box(bbox_xywh)
            and np.isfinite(confidence)
            and 0 <= confidence <= 1
        )
        self.confidences.append(float(confidence) if valid else 0.0)
        result = dict(action="reject", evicted=None, promoted_slot=None, gain=0.0)
        if (
            not valid
            or len(self.confidences) < self.window
            or min(self.confidences) < self.threshold
        ):
            result["reason"] = "confidence_window"
            return result
        if frame_idx - self.last_insert < self.interval:
            result["reason"] = "interval"
            return result
        z = np.asarray(feature() if callable(feature) else feature, dtype=np.float32)
        if z.ndim != 1 or not np.isfinite(z).all() or np.linalg.norm(z) < 1e-8:
            raise ValueError("Invalid ROI feature")
        z = z / np.linalg.norm(z)
        item = MemoryObservation(
            frame_idx,
            tuple(bbox_xywh),
            float(confidence),
            z,
            self.epoch,
            str(image_path),
            float(confidence),
        )
        evicted = self.items[3]
        self.items[3:] = self.items[4:] + [item]
        self.last_insert = frame_idx
        result.update(action="insert", reason="qualified")
        if evicted is not None:
            slot, gain = self._promote(evicted)
            result.update(evicted=evicted.frame_idx, promoted_slot=slot, gain=gain)
        return result
