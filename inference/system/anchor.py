"""Verify the actual M1 passed to the slow worker; never alter model decisions."""

import hashlib
import numpy as np


def image_digest(image):
    return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()


def describe_anchor(item):
    if item is None or getattr(item, "image_rgb", None) is None:
        raise RuntimeError("Slow M1 requires its actual source RGB image")
    return dict(
        slot="M1",
        frame_idx=int(item.frame_idx),
        bbox_xywh=[float(v) for v in item.bbox_xywh],
        image_path=str(item.image_path),
        image_sha256=image_digest(item.image_rgb),
    )


class AnchorAuditWorker:
    """Wrap one sequence. The existing worker still owns model and request copies."""

    def __init__(self, worker, sequence):
        self.worker, self.sequence = worker, sequence
        self.expected_anchor = self.initial_anchor = None
        self.pending = None
        self.checks = self.consumed_checks = self.empty_requests = 0

    def register_anchor(self, memory, *, image, frame, box, image_path):
        if self.pending is not None:
            raise RuntimeError(
                "Cannot replace initialization while a slow request is in flight"
            )
        slots = memory.slots()
        expected = dict(
            slot="M1",
            frame_idx=int(frame),
            bbox_xywh=[float(v) for v in box],
            image_path=str(image_path),
            image_sha256=image_digest(image),
        )
        if len(slots) != 6 or describe_anchor(slots[0]) != expected:
            raise RuntimeError(
                "Confirmed source did not replace the slow initialization M1"
            )
        if any(item is not None for item in slots[1:]):
            raise RuntimeError(
                "Reinitialization must create a clean bank, not insert a short memory"
            )
        self.expected_anchor = expected
        if self.initial_anchor is None:
            self.initial_anchor = expected
        return dict(expected)

    def submit(self, sequence, frame, image, language, slots):
        if sequence != self.sequence or self.pending is not None or len(slots) != 6:
            raise RuntimeError("Invalid audited slow request identity or slots")
        empty = all(item is None for item in slots)
        actual = None
        if not empty:
            actual = describe_anchor(slots[0])
            if self.expected_anchor is None or actual != self.expected_anchor:
                raise RuntimeError(
                    "Ordinary slow request retained an obsolete initialization M1"
                )
            self.checks += 1
        else:
            self.empty_requests += 1
        request_id = self.worker.submit(sequence, frame, image, language, slots)
        self.pending = dict(
            memory_empty=empty,
            memory_frames=[
                int(item.frame_idx) if item is not None else None for item in slots
            ],
            slow_anchor=actual,
            request_id=request_id,
            frame=int(frame),
        )
        return request_id

    def poll(self, block=False):
        result = self.worker.poll(block=block)
        if result is None:
            return None
        audit = self.pending
        if audit is None or (result["sequence"], result["frame"], result["id"]) != (
            self.sequence,
            audit["frame"],
            audit["request_id"],
        ):
            raise RuntimeError("Slow reply identity does not match anchor audit")
        if result["prediction"].get("memory_frames") != audit["memory_frames"]:
            raise RuntimeError(
                "Slow runtime consumed different memory frames from its audited input"
            )
        if result["prediction"].get("valid_memory_slots") != sum(
            x is not None for x in audit["memory_frames"]
        ):
            raise RuntimeError("Slow runtime memory count disagrees with audited input")
        if not audit["memory_empty"]:
            self.consumed_checks += 1
        self.pending = None
        return {**result, "input_memory_audit": audit}

    def summary(self):
        return dict(
            initial_slow_anchor=self.initial_anchor,
            slow_anchor=self.expected_anchor,
            slow_anchor_checks=self.checks,
            slow_anchor_consumed_checks=self.consumed_checks,
            slow_anchor_empty_requests=self.empty_requests,
            slow_initialization_anchor_verified=True,
        )
