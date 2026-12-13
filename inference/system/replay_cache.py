"""Bounded historical-frame replay, with no main-box search fallback.

The slow worker remains asynchronous. This first replay implementation runs at
the current frame boundary and its full cost must be included in stream time.
It uses only CPU images already consumed by the main stream. Model weights may
be shared read-only; candidate geometry, template and crop state are separate.
"""

from __future__ import annotations

from collections import OrderedDict
import math
import time


class ReplayUnavailable(ValueError):
    """The complete historical interval is no longer safely available."""


def _index(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def sample_replay_frames(source_frame, current_frame, max_steps=8):
    """Uniform causal indices, excluding the source and including the current.

    Integer ceiling avoids rounding-dependent duplicates. The largest temporal
    gap is ceil((current - source) / steps), including the first gap.
    """
    source_frame = _index(source_frame, "source_frame")
    current_frame = _index(current_frame, "current_frame")
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    if current_frame <= source_frame:
        raise ReplayUnavailable("source_not_historical")
    age = current_frame - source_frame
    count = min(age, max_steps)
    return [
        source_frame + (step * age + count - 1) // count for step in range(1, count + 1)
    ]


class ReplayFrameCache:
    """Bounded CPU RGB history; add only frames consumed by this sequence.

    The historical source image comes from the outstanding slow request. The
    current image is passed separately to apply_replay_reset. Every intervening
    frame must still exist, even if the step budget selects only some of them.
    add() copies by default so asynchronous reader buffer reuse is harmless.
    """

    def __init__(self, capacity=96, retain_cuda=False):
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self.retain_cuda = retain_cuda
        self.capacity = capacity
        self._frames = OrderedDict()
        self._latest = None

    def __len__(self):
        return len(self._frames)

    @property
    def frame_indices(self):
        return tuple(self._frames)

    def clear(self):
        self._frames.clear()
        self._latest = None

    def add(self, frame, image):
        frame = _index(frame, "frame")
        if self._latest is not None and frame <= self._latest:
            raise ValueError(
                "Replay images must be added in strictly increasing frame order"
            )
        from inference.cuda_jpeg_reader import CudaRGB

        # CUDA frames own immutable storage; retain it without a CPU round trip.
        self._frames[frame] = (
            image if self.retain_cuda and isinstance(image, CudaRGB) else image.copy()
        )
        self._latest = frame
        while len(self._frames) > self.capacity:
            self._frames.popitem(last=False)

    def plan(self, source_frame, current_frame, max_steps=8):
        frames = sample_replay_frames(source_frame, current_frame, max_steps)
        missing = [
            i for i in range(source_frame + 1, current_frame) if i not in self._frames
        ]
        if missing:
            raise ReplayUnavailable("cache_interval_incomplete")
        return frames

    def image(self, frame):
        return self._frames[frame]


def _valid_box(box):
    try:
        return (
            len(box) == 4
            and all(math.isfinite(float(v)) for v in box)
            and min(float(v) for v in box[2:]) > 0
        )
    except (TypeError, ValueError, OverflowError):
        return False


def apply_replay_reset(
    fast,
    historical_image,
    slow_box,
    current_image,
    frame,
    main,
    *,
    source_frame,
    cache,
    max_steps=8,
    mode="D",
    stable=False,
    grid_selection="margin",
    acceptable_fn=None,
    redundant_fn=None,
    prediction_factory=None,
):
    """Return (prediction, accepted, details), matching realtime_reset.apply_reset.

    Only an accepted candidate replaces fast.tracker. Rejected and deferred
    attempts leave the main tracker and its same-frame memory ROI untouched.
    Deferred retries call this again with the SAME source image/box/frame and
    the NEW current image/frame; they do not search around the main prediction.

    Optional callables enable CPU-only contract tests. Production defaults use
    the existing grid_candidate_acceptable and redundant_candidate functions.
    """
    if mode not in ("C", "D"):
        raise ValueError("Historical replay supports validated takeover modes C and D")
    started = time.perf_counter()
    indices = cache.frame_indices
    details = dict(
        accepted=False,
        qualified=False,
        deferred=False,
        candidate_confidence=None,
        main_confidence=float(main.confidence),
        candidate_box=None,
        main_box=list(main.bbox_xywh),
        search_box=None,
        method="historical_replay_position",
        selected_location="historical_replay_current",
        grid_selection=grid_selection,
        searches=[],
        planned_regions=1,
        searched_regions=0,
        early_stopped=False,
        stop_threshold_met=False,
        replay_source_frame=source_frame,
        replay_current_frame=frame,
        replay_source_box=None if slow_box is None else list(slow_box),
        replay_frames=[],
        replay_steps=0,
        replay_max_steps=max_steps,
        replay_trace=[],
        replay_cache_capacity=cache.capacity,
        replay_cache_oldest=indices[0] if indices else None,
        replay_cache_newest=indices[-1] if indices else None,
    )

    def reject(reason):
        details.update(
            rejection_reason=reason, candidate_seconds=time.perf_counter() - started
        )
        return main, False, details

    if not _valid_box(slow_box):
        return reject("invalid_slow_box")
    try:
        frames = cache.plan(source_frame, frame, max_steps)
    except ReplayUnavailable as error:
        return reject(str(error))
    details.update(replay_frames=frames, replay_age_frames=frame - source_frame)
    # The main tracker closes its feature capture before candidate probing. A
    # violated caller contract must never let replay replace the main ROI.
    if getattr(fast, "_capture_enabled", False):
        raise RuntimeError(
            "Historical replay must run after the main ROI capture closes"
        )
    candidate = fast.create_candidate_tracker()
    if candidate is fast.tracker:
        raise RuntimeError(
            "Historical replay requires an independent candidate tracker"
        )
    # Explicitly keep eager candidate execution separate from the graph whose
    # static outputs own the main frame's memory ROI. Never reuse that graph here.
    candidate.cuda_graph_enabled = False
    candidate.cuda_graph = None
    candidate.initialize(historical_image, {"init_bbox": list(slow_box)})
    search_box = list(slow_box)
    for replay_frame in frames:
        image = current_image if replay_frame == frame else cache.image(replay_frame)
        step_started = time.perf_counter()
        output = candidate.track(image, {"frame_index": replay_frame})
        raw_box = output.get("target_bbox")
        try:
            confidence = float(output.get("best_score"))
        except (TypeError, ValueError, OverflowError):
            confidence = float("nan")
        box = [float(v) for v in raw_box] if _valid_box(raw_box) else raw_box
        details["replay_trace"].append(
            dict(
                frame=replay_frame,
                search_box=list(search_box),
                box=box,
                confidence=confidence,
                seconds=time.perf_counter() - step_started,
            )
        )
        details["replay_steps"] += 1
        # Low intermediate confidence alone is not a gate. Invalid geometry or
        # nonfinite confidence cannot safely seed the next crop and is rejected.
        if not _valid_box(box) or not math.isfinite(confidence):
            if replay_frame == frame:
                details.update(candidate_box=box, candidate_confidence=confidence)
            return reject(
                "invalid_candidate"
                if replay_frame == frame
                else "invalid_intermediate_candidate"
            )
        # Candidate.track() itself advances its independent search geometry.
        # This value is for logging only; never write the main box into it.
        final_search_box = search_box
        search_box = box

    if acceptable_fn is None:
        from inference.core.slow_fast_sys.grid_search import (
            grid_candidate_acceptable,
        )

        acceptable_fn = grid_candidate_acceptable
    accepted = acceptable_fn(box, confidence, main.confidence, grid_selection)
    details.update(
        accepted=bool(accepted),
        qualified=bool(accepted),
        candidate_box=box,
        candidate_confidence=confidence,
        search_box=list(final_search_box),
        searched_regions=1,
        searches=[
            dict(
                location="historical_replay_current",
                frame=frame,
                search_box=list(final_search_box),
                box=box,
                confidence=confidence,
            )
        ],
    )
    if not accepted:
        if not _valid_box(box) or not math.isfinite(confidence):
            reason = "invalid_candidate"
        elif grid_selection == "margin":
            below_absolute = not confidence > 0.8
            below_margin = not confidence > main.confidence + 0.03
            reason = (
                "below_absolute_and_margin"
                if below_absolute and below_margin
                else "below_absolute"
                if below_absolute
                else "below_margin"
            )
        else:
            reason = "candidate_confidence_gate"
        return reject(reason)
    if mode == "D":
        if redundant_fn is None:
            from inference.core.slow_fast_sys.deferred_takeover import (
                redundant_candidate,
            )

            redundant_fn = redundant_candidate
        if redundant_fn(main.bbox_xywh, box, stable):
            details.update(accepted=False, deferred=True)
            return reject("stable_redundant")
    if prediction_factory is None:
        from inference.core.slow_fast_sys.lorat_runtime import FastPrediction

        prediction_factory = FastPrediction
    seconds = time.perf_counter() - started
    prediction = prediction_factory(list(box), confidence, seconds)
    fast.tracker = candidate
    details.update(candidate_seconds=seconds, rejection_reason=None)
    return prediction, True, details
