"""Coordinate the two CatchAnything profiles at causal sequence frame boundaries.

Owns startup, slow requests, replay, takeover and memory state; model backends are
injected. The retained sequence adapter also records events and final metrics.
"""

import json, time, math, os
from inference.interfaces import FastService, SlowService
from collections import deque
from inference.core.slow_fast_sys.deferred_takeover import main_stable
import numpy as np
from inference.core.slow_fast_sys.slow_schedule import next_slow_deadline
from inference.core.slow_fast_sys.io_utils import _image_paths, _read_rgb
from inference.core.slow_fast_sys.memory_runtime import HierarchicalMemoryRuntime


def valid(pred):
    box = pred["selected_bbox_xywh"]
    return (
        box is not None
        and len(box) == 4
        and all((math.isfinite(v) for v in box))
        and (min(box[2:]) > 0)
    )


def request_frame_snapshot(image, retain_owned=False):
    """Keep the independently owned CUDA frame alive through delayed replay."""
    if retain_owned:
        from inference.cuda_jpeg_reader import CudaRGB

        if isinstance(image, CudaRGB):
            return image
    return image.copy()


def unscored():
    return dict(
        available=False, auc=None, reason="GT is not loaded by the NL inference runner"
    )


def _run_sequence(
    entry,
    root,
    out,
    worker,
    fast,
    mode,
    memory_reset_policy="keep3",
    slow_fraction=0.1,
    slow_interval=200,
    replay_max_steps=2,
    replay_cache_frames=96,
    confidence_mean_threshold=0.75,
    confidence_mean_window=50,
    _prefetched=None,
    experiment_arm="baseline",
    max_frames=0,
    frame_paths=None,
    instant_threshold=0.75,
    startup_mode="sync",
    replay_storage="cpu",
):
    if not math.isfinite(instant_threshold) or not 0 < instant_threshold <= 1:
        raise ValueError("Invalid instant threshold")
    if startup_mode not in ("sync", "async") or replay_storage not in ("cpu", "gpu"):
        raise ValueError("Unknown startup or replay storage policy")
    if startup_mode == "sync":
        from inference.system.startup_sync import StartupController, text_initialization
    else:
        from inference.system.startup_async import (
            StartupController,
            text_initialization,
        )
    system_version = (
        "CatchAnything" if startup_mode == "sync" else "CatchAnything-Accelerate"
    )
    from inference.system.anchor import AnchorAuditWorker

    if confidence_mean_window != 50 or confidence_mean_threshold != 0.75:
        raise ValueError("Diagnostic confidence window must remain fixed")
    if experiment_arm not in ("baseline", "cold_all"):
        raise ValueError(experiment_arm)
    if max_frames != 0 and max_frames < 2:
        raise ValueError("Use zero for full sequences or at least two frames")
    sequence = entry["sequence"]
    images = (
        list(frame_paths)
        if frame_paths is not None
        else _image_paths(root / sequence / "imgs")
    )
    worker = AnchorAuditWorker(worker, sequence)
    if hasattr(fast, "begin_sequence"):
        fast.begin_sequence(sequence)
    original_count = int(entry.get("original_frames", entry["frames"]))
    if original_count != len(images):
        raise ValueError("Original sequence image count mismatch")
    count = min(original_count, max_frames) if max_frames else original_count
    out.mkdir(parents=True, exist_ok=True)
    safe = sequence.replace("/", "_")
    memory = HierarchicalMemoryRuntime(
        fast, cache_images_in_memory=True, reset_policy=memory_reset_policy
    )
    history = deque(maxlen=5)
    from inference.system.gate import MeanConfidenceGate

    mean_gate = MeanConfidenceGate(
        confidence_mean_threshold, window=confidence_mean_window
    )
    mean_decision = None
    from inference.system.replay_cache import ReplayFrameCache
    from inference.system.takeover import apply_replay_reset as _apply_replay_reset
    from functools import partial

    apply_replay_reset = partial(_apply_replay_reset, threshold=instant_threshold)
    replay_cache = ReplayFrameCache(
        capacity=replay_cache_frames, retain_cuda=replay_storage == "gpu"
    )
    events = []
    boxes = []
    intervals = []
    processing = []
    pending = None
    retry_at = None
    attempt = 0
    next_periodic = 200
    startup_kwargs = (
        {"original_count": original_count} if startup_mode == "sync" else {}
    )
    startup = StartupController(
        fast,
        worker,
        sequence,
        entry["language"],
        experiment_arm,
        count,
        **startup_kwargs,
    )
    started = time.perf_counter()
    initialization_attempts = []
    initialization_frame = None
    for frame in range(count):
        frame_started = time.perf_counter()
        rgb = (
            next(_prefetched)[1]
            if _prefetched is not None
            else _read_rgb(images[frame])
        )
        worker.submit(sequence, frame, rgb, entry["language"], [None] * 6)
        initial = worker.poll(block=True)
        if experiment_arm != "baseline":
            initial = text_initialization(initial)
        initial["frame_wall_seconds"] = time.perf_counter() - frame_started
        initialization_attempts.append(initial)
        if valid(initial["prediction"]):
            initialization_frame = frame
            break
        boxes.append([0.0, 0.0, 0.0, 0.0])
    (out / f"{safe}.initialization.jsonl").write_text(
        "".join((json.dumps(x) + "\n" for x in initialization_attempts))
    )
    if initialization_frame is None:
        failure = {
            "sequence": sequence,
            "mode": mode,
            "execution": "async",
            "status": "initialization_failed",
            "frames": count,
            "processed_frames": count,
            "stream_processed_frames": 0,
            "dropped_frames": 0,
            "initial_seconds": time.perf_counter() - started,
            "initialization_frame": None,
            "initialization_attempts": sum(
                (x.get("slow_call", True) for x in initialization_attempts)
            ),
            "initialization_failure_policy": "retry_every_frame",
            "metrics": unscored(),
            "initial_prediction": initial,
        }
        failure.update(system_version=system_version)
        failure.update(startup.summary())
        failure.update(worker.summary())
        failure["full_sequence_schedule_basis"] = "original_sequence_length"
        failure.update(
            experiment_arm=experiment_arm,
            original_sequence_frames=original_count,
            first_output_seconds=None,
            sample_frame_limit=max_frames,
            first100_schedule_basis="original_sequence_length",
            startup_consensus_iou=None,
            startup_max_observations=3,
            startup_sampling_offsets=[0, 5, 10],
            startup_anchor_policy="max_dual_head_iou_rebuild",
            confidence_mean_threshold=confidence_mean_threshold,
            confidence_mean_window=confidence_mean_window,
            replay_max_steps=replay_max_steps,
            replay_cache_frames=replay_cache_frames,
            memory_reset_policy=memory_reset_policy,
            fresh_candidate_search="history_replay",
            input_fps=0,
            slow_fraction=slow_fraction,
            slow_interval=slow_interval,
            stream_seconds=0.0,
            stream_fps=None,
            eof_drain_seconds=0.0,
            including_initial_fps=count / failure["initial_seconds"],
        )
        (out / f"{safe}.events.jsonl").write_text("")
        (out / f"{safe}.startup.jsonl").write_text("")
        (out / f"{safe}.summary.json").write_text(json.dumps(failure, indent=2))
        (out / f"{safe}.boxes.txt").write_text(
            "".join((",".join(map(str, b)) + "\n" for b in boxes))
        )
        return failure
    box = initial["prediction"]["selected_bbox_xywh"]
    if hasattr(fast, "select_slow_context"):
        fast.select_slow_context(initial)
    fast.initialize(rgb, box)
    memory.initialize(
        image_path=images[initialization_frame],
        image_rgb=rgb,
        bbox_xywh=box,
        frame_idx=initialization_frame,
    )
    worker.register_anchor(
        memory,
        image=rgb,
        frame=initialization_frame,
        box=box,
        image_path=images[initialization_frame],
    )
    boxes.append(box)
    startup.begin(initial, rgb, initialization_frame, started)
    initial_seconds = time.perf_counter() - started
    next_periodic = next_slow_deadline(
        original_count,
        initialization_frame,
        initialization_frame,
        slow_fraction,
        slow_interval,
    )
    shared_interval = (
        max(1, math.ceil(original_count * slow_fraction))
        if slow_fraction
        else slow_interval
    )
    minimum_call_interval = shared_interval
    last_slow_frame = initialization_frame
    stream_start = previous = time.perf_counter()
    latencies = []
    processed_indices = list(range(initialization_frame + 1))
    dropped = 0
    t = initialization_frame + 1
    while t < count:
        skipped = 0
        ready = time.perf_counter()
        tick = time.perf_counter()
        rgb = next(_prefetched)[1] if _prefetched is not None else _read_rgb(images[t])
        replay_cache.add(t, rgb)
        startup.add_frame(t, rgb)
        before = memory.frames()
        prediction = fast.track(rgb, t)
        main_confidence = float(prediction.confidence)
        mean_decision = mean_gate.observe(t, main_confidence)
        history.append((t, list(prediction.bbox_xywh), float(prediction.confidence)))
        stable = main_stable(history)
        reset = False
        delivery = None
        submission = None
        reason = None
        candidate = None
        (frame_main_tracker, frame_main_prediction) = (fast.tracker, prediction)
        startup_event = None
        startup_owned_frame = startup.active
        if startup_owned_frame:
            (prediction, startup_event) = startup.step(t, rgb, prediction)
        if startup_event and startup_event.get("accepted"):
            reset = True
            reason = "startup_confirmed"
            source = startup_event["source_frame"]
            startup_event["anchor_frame_before"] = memory.frames()[0]
            startup_event["slow_anchor_before"] = dict(worker.expected_anchor)
            memory = HierarchicalMemoryRuntime(
                fast, cache_images_in_memory=True, reset_policy=memory_reset_policy
            )
            memory.initialize(
                image_path=images[source],
                image_rgb=startup.observation_image(source),
                bbox_xywh=startup_event["source_box"],
                frame_idx=source,
            )
            startup_event["anchor_frame_after"] = memory.frames()[0]
            startup_event["slow_anchor_after"] = worker.register_anchor(
                memory,
                image=startup.observation_image(source),
                frame=source,
                box=startup_event["source_box"],
                image_path=images[source],
            )
            startup_event["anchor_reinitialized"] = True
            startup_event["non_anchor_slots_empty"] = True
            history.clear()
            retry_at = None
            attempt = 0
            mean_gate = MeanConfidenceGate(
                confidence_mean_threshold, window=confidence_mean_window
            )
            mean_decision = mean_gate.observe(t, float(prediction.confidence))
            assert pending is None
        if startup_event is None and startup_owned_frame:
            startup_event = dict(
                type="probation", active=startup.active, status=startup.status
            )
        retry_due = retry_at is not None and t >= retry_at
        periodic_due = retry_at is None and t >= next_periodic
        spacing_ready = True
        if pending is not None:
            delivery = worker.poll()
        if delivery is not None:
            if valid(delivery["prediction"]):
                if hasattr(fast, "select_slow_context"):
                    fast.select_slow_context(delivery)
                (prediction, reset, candidate) = apply_replay_reset(
                    fast,
                    pending["image"],
                    delivery["prediction"]["selected_bbox_xywh"],
                    rgb,
                    t,
                    prediction,
                    source_frame=delivery["frame"],
                    cache=replay_cache,
                    max_steps=replay_max_steps,
                    mode=mode,
                    stable=stable,
                    mean_decision=mean_decision,
                )
                assert not candidate.get("deferred"), (
                    "Public takeover never defers candidates"
                )
                if not reset:
                    reason = "candidate_rejected"
                retry_at = None
            else:
                reason = "invalid_no_reset"
                retry_at = t + 5 if attempt < 3 else None
            delivery.update(
                delivery_frame=t,
                age_frames=t - delivery["frame"],
                latency_seconds=time.perf_counter() - pending["submitted"],
                attempt=attempt,
            )
            pending = None
        retry_due = retry_at is not None and t >= retry_at
        periodic_due = retry_at is None and t >= next_periodic
        if (
            not startup_owned_frame
            and (not startup.active)
            and (delivery is None)
            and (pending is None)
            and (retry_due or periodic_due)
        ):
            call_reason = "retry" if retry_due else "periodic"
            if retry_due:
                attempt += 1
            else:
                attempt = 0
                if periodic_due:
                    next_periodic = next_slow_deadline(
                        original_count,
                        initialization_frame,
                        t,
                        slow_fraction,
                        slow_interval,
                    )
            retry_at = None
            submitted = time.perf_counter()
            taskid = worker.submit(sequence, t, rgb, entry["language"], memory.slots())
            submission = {
                "id": taskid,
                "frame": t,
                "attempt": attempt,
                "reason": call_reason,
                "memory_frames": memory.frames(),
                "slow_anchor": dict(worker.expected_anchor),
            }
            pending = {
                "image": request_frame_snapshot(
                    rgb, getattr(fast, "system_optimized", False)
                ),
                "submitted": submitted,
                "frame": t,
            }
        if reset:
            history.clear()
            if reason == "startup_confirmed":
                update = {
                    "action": "initialize",
                    "reason": "startup_confirmed_new_anchor",
                }
            else:
                memory.on_reset()
                update = {"action": "preserve", "reason": "reset_frame_skip"}
        else:
            update = memory.update(
                frame_idx=t,
                image_path=images[t],
                image_rgb=rgb,
                bbox_xywh=prediction.bbox_xywh,
                confidence=prediction.confidence,
            )
        now = time.perf_counter()
        intervals.append(now - previous)
        previous = now
        processing.append(now - tick)
        boxes.append(prediction.bbox_xywh)
        processed_indices.append(t)
        latencies.append(now - ready)
        events.append(
            {
                "frame": t,
                "bbox": prediction.bbox_xywh,
                "confidence": prediction.confidence,
                "startup_event": startup_event,
                "auxiliary_event": None,
                "main_confidence": main_confidence,
                "confidence_mean_gate": mean_decision,
                "confidence_trigger": None,
                "reset": reset,
                "reason": reason,
                "submission": submission,
                "delivery": delivery,
                "retry_at": retry_at,
                "bank_before": before,
                "bank_after": memory.frames(),
                "memory_update": update,
                "output_interval_seconds": intervals[-1],
                "candidate": candidate,
                "main_stable": stable,
                "deferred_event": None,
                "deferred_pending": None,
                "dropped_before": skipped,
                "capture_timestamp": ready,
                "output_timestamp": now,
                "capture_to_output_seconds": now - ready,
                "processing_seconds": now - tick,
            }
        )
        t += 1
    stream_seconds = time.perf_counter() - stream_start
    drain_start = time.perf_counter()
    discarded = worker.poll(block=True) if pending else None
    startup.finish()
    drain_seconds = time.perf_counter() - drain_start
    metrics = unscored()
    summary = {
        "sequence": sequence,
        "mode": mode,
        "status": "complete",
        "frames": count,
        "initial_seconds": initial_seconds,
        "stream_seconds": stream_seconds,
        "stream_fps": (
            (len(processed_indices) - initialization_frame - 1) / stream_seconds
            if stream_seconds
            else None
        ),
        "stream_processed_frames": len(processed_indices) - initialization_frame - 1,
        "initialization_frame": initialization_frame,
        "initialization_attempts": len(initialization_attempts),
        "initialization_failure_policy": "retry_every_frame",
        "slow_fraction": slow_fraction,
        "slow_interval": slow_interval,
        "shared_call_interval_frames": None,
        "minimum_call_interval_frames": None,
        "maximum_call_interval_frames": None,
        "confidence_trigger": None,
        "confidence_trigger_submissions": sum(
            (
                e["submission"] is not None
                and e["submission"]["reason"].startswith("confidence_")
                for e in events
            )
        ),
        "confidence_mean_threshold": confidence_mean_threshold,
        "confidence_mean_window": confidence_mean_window,
        "confidence_gate_policy": "main_mean_window",
        "main_instant_confidence_max": None,
        "replay_image_storage": (
            "gpu-owned-original-rgb"
            if replay_storage == "gpu"
            else "cpu-original-uint8-on-demand-upload"
        ),
        "replay_max_steps": replay_max_steps,
        "replay_cache_frames": replay_cache_frames,
        "execution": "async",
        "fresh_candidate_search": "history_replay",
        "deferred_candidate_search": "history_replay",
        "controlled_delay_frames": 0,
        "memory_reset_policy": memory_reset_policy,
        "input_fps": 0,
        "latency_basis": "frame_processing_start",
        "processed_frames": len(processed_indices),
        "dropped_frames": dropped,
        "drop_rate": dropped / max(1, count - 1),
        "capture_to_output_ms": {
            k: float(np.percentile(latencies or [0.0], q) * 1000)
            for (k, q) in [("p50", 50), ("p95", 95), ("p99", 99), ("max", 100)]
        },
        "candidate_evaluations": sum((e["candidate"] is not None for e in events)),
        "candidate_rejections": sum(
            (
                e["candidate"] is not None and (not e["candidate"]["accepted"])
                for e in events
            )
        ),
        "including_initial_fps": len(processed_indices)
        / (initial_seconds + stream_seconds),
        "eof_drain_seconds": drain_seconds,
        "eof_discarded": discarded,
        "metrics": metrics,
        "submissions": sum((e["submission"] is not None for e in events)),
        "deliveries": sum((e["delivery"] is not None for e in events)),
        "resets": sum((e["reset"] for e in events)),
        "retries": sum(
            (
                e["submission"] is not None and e["submission"]["attempt"] > 0
                for e in events
            )
        ),
        "output_interval_ms": {
            "p50": float(np.percentile(intervals or [0.0], 50) * 1000),
            "p95": float(np.percentile(intervals or [0.0], 95) * 1000),
            "p99": float(np.percentile(intervals or [0.0], 99) * 1000),
            "max": max(intervals, default=0.0) * 1000,
        },
        "gaps_over_100ms": sum((x > 0.1 for x in intervals)),
    }
    summary.update(
        system_version=system_version,
        confidence_gate_policy="post_replay_main_instant_only",
        mean_gate_enabled=False,
        takeover_policy_revision="instant-only",
        main_instant_confidence_max=instant_threshold,
        pre_replay_gate=False,
        ordinary_overlap_deferral=False,
    )
    summary.update(startup.summary())
    summary.update(worker.summary())
    summary["full_sequence_schedule_basis"] = "original_sequence_length"
    summary.update(
        experiment_arm=experiment_arm,
        original_sequence_frames=original_count,
        first_output_seconds=initial_seconds,
        sample_frame_limit=max_frames,
        startup_consensus_iou=None,
        startup_max_observations=3,
        startup_sampling_offsets=[0, 5, 10],
        startup_anchor_policy="max_dual_head_iou_rebuild",
        first100_schedule_basis="original_sequence_length",
    )
    safe = sequence.replace("/", "_")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{safe}.startup.jsonl").write_text(
        "".join((json.dumps(e) + "\n" for e in startup.log))
    )
    (out / f"{safe}.events.jsonl").write_text(
        "".join((json.dumps(e) + "\n" for e in events))
    )
    (out / f"{safe}.summary.json").write_text(json.dumps(summary, indent=2))
    (out / f"{safe}.boxes.txt").write_text(
        "".join((",".join((str(float(v)) for v in box)) + "\n" for box in boxes))
    )
    print(
        "async",
        sequence,
        "FPS",
        round(summary["stream_fps"], 2) if summary["stream_fps"] is not None else None,
        "AUC",
        round(metrics["auc"] * 100, 2) if metrics["auc"] is not None else "unscored",
        flush=True,
    )
    return summary


def run_sequence(entry, root, out, worker, fast, mode="D", **kwargs):
    if not getattr(fast, "handoff_acceleration", False):
        return _run_sequence(entry, root, out, worker, fast, mode, **kwargs)
    from inference.reader import prefetch_rgb as _prefetch_rgb

    images = kwargs.get("frame_paths")
    if images is None:
        images = _image_paths(root / entry["sequence"] / "imgs")
    limit = kwargs.get("max_frames", 0)
    stream = _prefetch_rgb(images[:limit] if limit else images, workers=2)
    try:
        return _run_sequence(
            entry, root, out, worker, fast, mode, _prefetched=stream, **kwargs
        )
    finally:
        stream.close()


class Coordinator:
    """Own the injected model services and apply the selected CatchAnything policy.

    The fast backend handles geometry/template forwards; the slow service handles
    language localization. All trigger, delivery, replay, M1 rebuild and takeover
    decisions reside in this module and the startup/gate helpers it calls.
    """

    PARAMETERS = dict(
        confidence_mean_threshold=0.75,
        confidence_mean_window=50,
        replay_max_steps=2,
        replay_cache_frames=96,
        slow_fraction=0.1,
    )

    def __init__(self, fast: FastService, slow: SlowService):
        (self.fast, self.slow) = (fast, slow)

    def evaluate_sequence(
        self,
        entry,
        dataset_root,
        output,
        *,
        max_frames=0,
        warmup=False,
        frame_paths=None,
    ):
        return run_sequence(
            entry,
            dataset_root,
            output,
            self.slow,
            self.fast,
            mode="D",
            experiment_arm="baseline" if warmup else "cold_all",
            max_frames=max_frames,
            frame_paths=frame_paths,
            **self.PARAMETERS,
        )

    def prepare_candidate_graph(self, image):
        candidate = self.fast.create_candidate_tracker()
        candidate.initialize(
            image,
            {
                "init_bbox": [
                    0.0,
                    0.0,
                    max(2.0, image.shape[1] / 4),
                    max(2.0, image.shape[0] / 4),
                ]
            },
        )
        candidate.track(image)
        self.fast.seal_graphs()
