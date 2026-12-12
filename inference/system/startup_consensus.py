"""Causal startup confirmation from independent slow observations.

No annotation, language, memory, or main-prediction input enters this module.
The caller supplies one already selected slow box per observed source frame;
startup request scheduling and the eventual tracker/memory commit belong to
the caller. An older observation is tracked through *every* intervening frame
before it is compared with a new slow observation at that same frame.

Candidate trackers share only the loaded model weights with the main tracker.
Neither successful confirmation nor propagation commits any main state.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time


@dataclass(frozen=True)
class StartupPrediction:
    bbox_xywh: list[float]
    confidence: float
    seconds: float


def valid_box(box):
    """Finite xywh with positive extent; image clipping stays with LoRAT."""
    try:
        return (
            len(box) == 4
            and all(math.isfinite(float(x)) for x in box)
            and float(box[2]) > 0
            and float(box[3]) > 0
        )
    except (TypeError, ValueError, OverflowError):
        return False


def box_iou(left, right):
    if not valid_box(left) or not valid_box(right):
        return 0.0
    x, y, w, h = (float(v) for v in left)
    a, b, c, d = (float(v) for v in right)
    intersection = max(0.0, min(x + w, a + c) - max(x, a)) * max(
        0.0, min(y + h, b + d) - max(y, b)
    )
    return intersection / (w * h + c * d - intersection)


def _frame(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("frame must be a nonnegative integer")
    return value


def _finite_number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _log_box(value):
    # Malformed model outputs must not introduce NaN/Inf into JSON diagnostics.
    return [float(v) for v in value] if valid_box(value) else None


def propagate_candidate(
    fast,
    source_frame,
    source_image,
    source_box,
    current_frame,
    current_image,
    cache,
    prediction_factory=None,
):
    """Return ``(independent_tracker, prediction, details)`` without committing.

    A geometry/confidence or cache failure returns ``(None, None, details)``.
    Runtime/model errors propagate instead of being mislabeled as rejection.
    Same-frame propagation initializes a candidate without a forward, as the
    normal runtime does; its confidence is the initialization sentinel 1.0.
    Historical propagation requires a complete cache interval and visits every
    frame, using explicit endpoint images and no main-location fallback.
    """
    started = time.perf_counter()
    source_frame, current_frame = _frame(source_frame), _frame(current_frame)
    details = dict(
        valid=False,
        source_frame=source_frame,
        current_frame=current_frame,
        source_box=_log_box(source_box),
        replay_frames=[],
        replay_trace=[],
        replay_steps=0,
        candidate_box=None,
        candidate_confidence=None,
        initialization_confidence=False,
        rejection_reason=None,
    )

    def reject(reason):
        details.update(rejection_reason=reason, seconds=time.perf_counter() - started)
        return None, None, details

    if not valid_box(source_box):
        return reject("invalid_source_box")
    if source_frame > current_frame:
        return reject("future_source_frame")
    # Check every image before initializing any candidate. The source/current
    # endpoint images are owned by the slow request/caller, not the ring cache.
    indices = set(cache.frame_indices)
    missing = [i for i in range(source_frame + 1, current_frame) if i not in indices]
    if missing:
        details["missing_frames"] = missing
        return reject("cache_interval_incomplete")
    if getattr(fast, "_capture_enabled", False):
        raise RuntimeError("Startup candidate must run after main ROI capture closes")
    if getattr(fast, "uses_conditioned_head", False):
        raise RuntimeError("Startup confirmation requires the bridge-free fast model")
    candidate = fast.create_candidate_tracker()
    if candidate is fast.tracker:
        raise RuntimeError("Startup confirmation requires an independent tracker")
    candidate.cuda_graph_enabled = False
    candidate.cuda_graph = None
    initialized = candidate.initialize(source_image, {"init_bbox": list(source_box)})
    # The real tracker clips initialization to the image. Validate and log that
    # actual state, instead of using an out-of-image source as a valid seed.
    if isinstance(initialized, dict) and "target_bbox" in initialized:
        box = _log_box(initialized["target_bbox"])
        if box is None:
            return reject("invalid_initialized_candidate")
    else:
        box = [float(v) for v in source_box]
    confidence = 1.0
    frames = list(range(source_frame + 1, current_frame + 1))
    details["replay_frames"] = frames
    details["initialization_confidence"] = not frames
    for frame in frames:
        image = current_image if frame == current_frame else cache.image(frame)
        step_started = time.perf_counter()
        output = candidate.track(image, {"frame_index": frame})
        next_box = _log_box(output.get("target_bbox"))
        score = _finite_number(output.get("best_score"))
        details["replay_trace"].append(
            dict(
                frame=frame,
                search_box=box,
                box=next_box,
                confidence=score,
                seconds=time.perf_counter() - step_started,
            )
        )
        details["replay_steps"] += 1
        if next_box is None or score is None:
            return reject(
                "invalid_candidate"
                if frame == current_frame
                else "invalid_intermediate_candidate"
            )
        box, confidence = next_box, score
    elapsed = time.perf_counter() - started
    factory = prediction_factory or StartupPrediction
    prediction = factory(list(box), confidence, elapsed)
    details.update(
        valid=True,
        candidate_box=list(box),
        candidate_confidence=confidence,
        seconds=elapsed,
    )
    return candidate, prediction, details


class StartupConsensus:
    """At most three time-distinct observations; any consistent pair confirms.

    Each observation has one vote, regardless of whether the model has one or
    multiple output heads. A pair agrees when the earlier box, independently
    tracked to the later source frame, has IoU >= ``iou_threshold`` with that
    later slow box. The newest slow box in a consistent pair is the proposed
    anchor. Caller must propagate it to the *current* stream frame before an
    online commit; previously emitted predictions are never rewritten here.
    """

    def __init__(self, fast, iou_threshold=0.5, max_observations=3):
        if not math.isfinite(float(iou_threshold)) or not 0 < iou_threshold <= 1:
            raise ValueError("iou_threshold must be in (0, 1]")
        if (
            isinstance(max_observations, bool)
            or not isinstance(max_observations, int)
            or not 2 <= max_observations <= 3
        ):
            raise ValueError("max_observations must be 2 or 3")
        self.fast = fast
        self.iou_threshold = float(iou_threshold)
        self.max_observations = max_observations
        self.observations = []
        self.confirmation = None

    @property
    def exhausted(self):
        return (
            self.confirmation is not None
            or len(self.observations) >= self.max_observations
        )

    def observation_image(self, frame):
        for item in self.observations:
            if item["frame"] == frame:
                return item["image"]
        raise KeyError(frame)

    def add_observation(self, frame, image, box, cache):
        frame = _frame(frame)
        details = dict(
            confirmed=False,
            source_frame=None,
            source_box=None,
            pair_iou=None,
            pair_frames=None,
            comparisons=[],
            observation_frame=frame,
            observation_box=_log_box(box),
            observation_count=len(self.observations),
            iou_threshold=self.iou_threshold,
            reason=None,
        )
        if any(item["frame"] == frame for item in self.observations):
            details["reason"] = "duplicate_source_frame"
            return details
        if self.confirmation is not None:
            details["reason"] = "already_confirmed"
            return details
        if len(self.observations) >= self.max_observations:
            details["reason"] = "observation_budget_exhausted"
            return details
        if self.observations and frame < self.observations[-1]["frame"]:
            details["reason"] = "out_of_order_source_frame"
            return details
        # Invalid independent localization still consumes its frame's attempt.
        previous = list(self.observations)
        self.observations.append(
            dict(frame=frame, image=image.copy(), box=_log_box(box))
        )
        details["observation_count"] = len(self.observations)
        if not valid_box(box):
            details["reason"] = "invalid_observation"
            return details
        best = None
        for old in previous:
            if old["box"] is None:
                continue
            _, prediction, replay = propagate_candidate(
                self.fast,
                old["frame"],
                old["image"],
                old["box"],
                frame,
                image,
                cache,
            )
            overlap = None if prediction is None else box_iou(prediction.bbox_xywh, box)
            comparison = dict(
                earlier_frame=old["frame"],
                later_frame=frame,
                aligned_iou=overlap,
                replay=replay,
            )
            details["comparisons"].append(comparison)
            if overlap is not None and overlap >= self.iou_threshold:
                if best is None or overlap > best["aligned_iou"]:
                    best = comparison
        if best is not None:
            details.update(
                confirmed=True,
                source_frame=frame,
                source_box=_log_box(box),
                pair_iou=best["aligned_iou"],
                pair_frames=[best["earlier_frame"], frame],
                reason="two_distinct_aligned_observations",
            )
            self.confirmation = dict(details)
        else:
            details["reason"] = (
                "no_consistent_pair"
                if self.exhausted
                else "awaiting_independent_observation"
            )
        return details
