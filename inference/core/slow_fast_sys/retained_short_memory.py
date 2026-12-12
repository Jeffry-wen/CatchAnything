"""Keep historical short slots without relabelling their template-dependent features."""

import copy
from .hierarchical_memory import HierarchicalMemoryBank


class RetainedShortBank(HierarchicalMemoryBank):
    def __init__(self, *, reset_policy, **kwargs):
        super().__init__(**kwargs)
        if reset_policy not in ("keep3", "replace2"):
            raise ValueError(reset_policy)
        self.reset_policy = reset_policy
        self.replace_frames = []

    def reset(self):
        retained = [
            None if item is None else copy.copy(item) for item in self.items[3:]
        ]
        super().reset()
        self.items[3:] = retained
        self.replace_frames = (
            [item.frame_idx for item in retained[1:] if item is not None]
            if self.reset_policy == "replace2"
            else []
        )

    def _promote(self, candidate):
        # Old-template ROI vectors must not vote in new-template coverage.
        if candidate.epoch != self.epoch:
            return None, 0.0
        return super()._promote(candidate)

    def update(self, frame_idx, bbox_xywh, confidence, feature, image_path=""):
        previous = list(self.items[3:])
        self.replace_frames = [
            t
            for t in self.replace_frames
            if any(x is not None and x.frame_idx == t for x in previous)
        ]
        result = super().update(frame_idx, bbox_xywh, confidence, feature, image_path)
        if result["action"] == "insert" and self.replace_frames:
            target = self.replace_frames.pop(0)
            new = self.items[5]
            # During the two replacements, the oldest retained M4 stays untouched.
            replaced = [
                new if item is not None and item.frame_idx == target else item
                for item in previous
            ]
            occupied = sorted(
                (x for x in replaced if x is not None), key=lambda x: x.frame_idx
            )
            self.items[3:] = [None] * (3 - len(occupied)) + occupied
            result.update(
                evicted=target,
                promoted_slot=None,
                gain=0.0,
                replacement_policy="replace2",
            )
        return result
