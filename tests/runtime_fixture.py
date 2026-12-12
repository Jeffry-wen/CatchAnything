"""Deterministic integration fixture for CatchAnything.

Only image I/O, model services, and memory feature extraction are substituted. The
startup consensus, slow-input anchor audit, deadlines, instantaneous gate, replay cache,
candidate recovery, event serialization, and timing-file export stay real.
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from inference.system import async_tracking as runtime
from inference.core.slow_fast_sys.lorat_runtime import FastPrediction


class Clock:
    def __init__(self):
        self.now = 1.0

    def perf_counter(self):
        self.now += 0.000001
        return self.now

    def advance(self, seconds):
        self.now += seconds


class Candidate:
    def __init__(self, clock, score=0.1):
        self.clock, self.score = clock, score
        self.calls = []
        self.cropping_provider = SimpleNamespace(initialize=self.set_crop)

    def set_crop(self, box):
        self.crop_state = np.asarray(box, dtype=float).copy()

    def initialize(self, image, info):
        self.template_frame = int(image[0, 0, 0])
        self.template_box = list(info["init_bbox"])
        x, y, w, h = self.template_box
        self.state_xyxy = np.array([x, y, x + w, y + h], dtype=float)
        self.set_crop(self.state_xyxy)
        self.clock.advance(0.0002)
        return {"target_bbox": list(self.template_box)}

    def track(self, image, info=None):
        frame = int(image[0, 0, 0])
        self.calls.append(
            dict(
                frame=frame,
                search=self.crop_state.tolist(),
                template_frame=self.template_frame,
            )
        )
        self.clock.advance(0.0003)
        x, y, x2, y2 = self.state_xyxy
        return dict(target_bbox=[x, y, x2 - x, y2 - y], best_score=self.score)


class Fast:
    handoff_acceleration = False
    _capture_enabled = False
    uses_conditioned_head = False

    def __init__(self, clock, score=0.1, main_box=None):
        self.clock, self.score = clock, score
        self.main_box = main_box or [40.0, 40.0, 8.0, 8.0]
        self.candidates, self.tracked, self.resets = [], [], []
        self.tracker = Candidate(clock, score)

    def begin_sequence(self, sequence):
        self.sequence = sequence

    def initialize(self, image, box):
        self.tracker.initialize(image, {"init_bbox": box})
        return FastPrediction(list(box), 1.0, 0.0002)

    def track(self, image, frame):
        self.tracked.append(frame)
        self.clock.advance(0.001)
        return FastPrediction(list(self.main_box), self.score, 0.001)

    def reset(self, image, box):
        self.resets.append(dict(frame=int(image[0, 0, 0]), box=list(box)))
        self.clock.advance(0.0002)
        return FastPrediction(list(box), 1.0, 0.0002)

    def create_candidate_tracker(self):
        tracker = Candidate(self.clock, self.score)
        self.candidates.append(tracker)
        return tracker


class Memory:
    """Retain actual M1 image/box provenance for the real AnchorAuditWorker."""

    def __init__(self, *args, **kwargs):
        self.items = [None] * 6

    def initialize(self, **kwargs):
        self.items = [SimpleNamespace(**kwargs)] + [None] * 5

    def frames(self):
        return [None if item is None else item.frame_idx for item in self.items]

    def slots(self):
        return self.items

    def on_reset(self):
        pass

    def update(self, **kwargs):
        return dict(action="noop", reason="CPU feature service substitute")


class Slow:
    def __init__(self, clock, *, invalid_initial=False, delay=3, slow_box=None):
        self.clock, self.delay = clock, delay
        self.invalid_initial = invalid_initial
        self.slow_box = slow_box or [2.0, 2.0, 8.0, 8.0]
        self.frame = -1
        self.pending = None
        self.requests, self.polls = [], []

    def read(self, path):
        self.frame = int(Path(path).stem)
        self.clock.advance(0.002)
        return np.full((64, 64, 3), self.frame, dtype=np.int32)

    def submit(self, sequence, frame, image, language, slots):
        if self.pending is not None:
            raise AssertionError("Overlapping slow requests")
        if int(image[0, 0, 0]) != frame:
            raise AssertionError("Slow source frame and image mismatch")
        if language != "the target":
            raise AssertionError("Unexpected language/GT leakage")
        request = dict(
            id=len(self.requests),
            sequence=sequence,
            frame=frame,
            submitted_at=self.frame,
            memory_frames=[None if slot is None else slot.frame_idx for slot in slots],
        )
        self.requests.append(request)
        self.pending = request
        return request["id"]

    def poll(self, block=False):
        self.polls.append(
            dict(
                frame=self.frame,
                block=block,
                source=None if self.pending is None else self.pending["frame"],
            )
        )
        if self.pending is None:
            return None
        if not block and self.frame < self.pending["submitted_at"] + self.delay:
            return None
        if block:
            self.clock.advance(0.25)
        request, self.pending = self.pending, None
        box = (
            None
            if self.invalid_initial and request["frame"] == 0
            else list(self.slow_box)
        )
        return dict(
            id=request["id"],
            sequence=request["sequence"],
            frame=request["frame"],
            worker_seconds=0.25,
            prediction=dict(
                selected_bbox_xywh=box,
                ar_bbox_xywh=box,
                continuous_bbox_xywh=box,
                memory_frames=request["memory_frames"],
                valid_memory_slots=sum(x is not None for x in request["memory_frames"]),
            ),
        )


class RuntimeContracts(unittest.TestCase):
    def run_arm(
        self,
        arm,
        *,
        count=120,
        limit=0,
        score=0.1,
        invalid_initial=False,
        slow_box=None,
        baseline=False,
        delay=3,
        warmup=False,
    ):
        from inference.benchmark import timing_file
        from inference.common import sequence_key

        clock = Clock()
        fast = Fast(clock, score=score)
        slow = Slow(
            clock, invalid_initial=invalid_initial, slow_box=slow_box, delay=delay
        )
        entry = dict(
            sequence="sequence",
            language="the target",
            frames=count,
            original_frames=count,
        )
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            destination = output / "sequences" / sequence_key("sequence")
            model = runtime.Coordinator(fast, slow)
            model.PARAMETERS = dict(model.PARAMETERS, **parameters(arm))
            with (
                patch.object(runtime, "HierarchicalMemoryRuntime", Memory),
                patch.object(runtime, "_read_rgb", slow.read),
                patch.object(runtime.time, "perf_counter", clock.perf_counter),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                summary = model.evaluate_sequence(
                    entry,
                    output,
                    destination,
                    max_frames=limit,
                    warmup=warmup,
                    frame_paths=[Path(f"{i}.jpg") for i in range(count)],
                )
            events = [
                json.loads(line)
                for line in (destination / "sequence.events.jsonl")
                .read_text()
                .splitlines()
            ]
            initialization = [
                json.loads(line)
                for line in (destination / "sequence.initialization.jsonl")
                .read_text()
                .splitlines()
            ]
            boxes = np.loadtxt(
                destination / "sequence.boxes.txt", delimiter=",", ndmin=2
            )
            timing_file(output, summary)
            times = np.loadtxt(destination / "sequence.boxes.time.txt", ndmin=1)
        self.assertIsNone(
            slow.pending, "Slow responses must be drained before returning"
        )
        self.assertEqual(len(times), min(count, limit) if limit else count)
        self.assertTrue(np.all(np.isfinite(times) & (times > 0)))
        return SimpleNamespace(
            summary=summary,
            events=events,
            initialization=initialization,
            boxes=boxes,
            times=times,
            fast=fast,
            slow=slow,
        )


PROFILE = "single_gpu"


def parameters(arm=None):
    from inference.profiles import PROFILES

    s = PROFILES[PROFILE]
    return dict(
        startup_mode=s["startup"],
        replay_storage=s["replay_storage"],
        instant_threshold=s["instant_threshold"],
        replay_max_steps=s["replay_max_steps"],
        replay_cache_frames=s["replay_cache_frames"],
        confidence_mean_threshold=0.75,
        confidence_mean_window=50,
    )
