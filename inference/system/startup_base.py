"""Bounded startup observations. No dataset, GT, or evaluation metric is accessible here."""

import time
import os
from inference.system.startup_guard import StartupConflictGuard
from inference.system.replay_cache import ReplayFrameCache
from inference.system.startup_consensus import (
    StartupConsensus,
    propagate_candidate,
    valid_box,
    box_iou,
)


def text_initialization(result):
    """Change only startup output routing; preserve both original model heads."""
    original = result["prediction"]
    box = original.get("ar_bbox_xywh")
    if not valid_box(box):
        return {
            **result,
            "model_prediction": original,
            "initialization_policy": "text_first_fallback_selected",
        }
    return {
        **result,
        "model_prediction": original,
        "initialization_policy": "text_first",
        "prediction": {
            **original,
            "selected_bbox_xywh": list(box),
            "selected_branch": "startup_text",
        },
    }


def dual_iou(prediction):
    text, continuous = (
        prediction.get("ar_bbox_xywh"),
        prediction.get("continuous_bbox_xywh"),
    )
    return (
        box_iou(text, continuous) if valid_box(text) and valid_box(continuous) else None
    )


class StartupController:
    def __init__(self, fast, worker, sequence, language, arm, count):
        self.fast, self.worker = fast, worker
        self.sequence, self.language, self.arm, self.count = (
            sequence,
            language,
            arm,
            count,
        )
        self.cache = ReplayFrameCache(capacity=count + 1)
        self.consensus = StartupConsensus(fast, iou_threshold=0.5)
        self.conflict_guard = StartupConflictGuard()
        self.conflict_guard_enabled = False
        self.active = self.enabled = False
        self.pending = None
        self.log, self.observations = [], []
        self.extra_calls = 0
        self.confirmation = None
        self.status = "not_started"
        self.initial_dual_iou = None

    def _observe_log(self, result, delivery_frame, *, initial=False):
        pred = result["prediction"]
        raw = result.get("model_prediction", pred)
        row = dict(
            type="observation",
            initial=initial,
            source_frame=result["frame"],
            delivery_frame=delivery_frame,
            source_box=pred.get("selected_bbox_xywh"),
            request_id=result["id"],
            memory_empty=True,
            text_box=raw.get("ar_bbox_xywh"),
            continuous_box=raw.get("continuous_bbox_xywh"),
            dual_iou=dual_iou(raw),
            raw_prediction=raw,
            valid=valid_box(pred.get("selected_bbox_xywh")),
            worker_seconds=result.get("worker_seconds"),
        )
        self.observations.append(row)
        self.log.append(row)
        return row

    def begin(self, initial, image, frame, started):
        self.started = started
        self.initial_frame = frame
        raw = initial.get("model_prediction", initial["prediction"])
        self.initial_dual_iou = dual_iou(raw)
        self.enabled = self.arm == "cold_all" or (
            self.arm == "cold_disagreement"
            and self.initial_dual_iou is not None
            and self.initial_dual_iou < 0.3
        )
        self.active = self.enabled
        self.status = "probation" if self.enabled else "not_requested"
        self._observe_log(initial, frame, initial=True)
        if self.enabled:
            self.cache.add(frame, image)
            self.consensus.add_observation(
                frame, image, initial["prediction"]["selected_bbox_xywh"], self.cache
            )
            self.targets = [frame + 5, frame + 10]
            self.target_index = 0

    def add_frame(self, frame, image):
        if self.active:
            self.cache.add(frame, image)

    def observation_image(self, frame):
        return self.consensus.observation_image(frame)

    def step(self, frame, image, main):
        if not self.active:
            return main, None
        self.conflict_guard.observe(frame, main.confidence)
        decision = None
        if self.pending is not None:
            response = self.worker.poll()
            if response is not None:
                source = self.pending["source_frame"]
                if (response["sequence"], response["frame"], response["id"]) != (
                    self.sequence,
                    source,
                    self.pending["request_id"],
                ):
                    raise RuntimeError("Stale startup response")
                response = text_initialization(response)
                self._observe_log(response, frame)
                evidence = self.consensus.add_observation(
                    source,
                    self.cache.image(source),
                    response["prediction"]["selected_bbox_xywh"],
                    self.cache,
                )
                decision = dict(type="consensus", delivery_frame=frame, **evidence)
                self.log.append(decision)
                self.pending = None
                if evidence["confirmed"]:
                    candidate, prediction, replay = propagate_candidate(
                        self.fast,
                        source,
                        self.observation_image(source),
                        evidence["source_box"],
                        frame,
                        image,
                        self.cache,
                    )
                    if candidate is not None:
                        guard = self.conflict_guard.evaluate(
                            main.bbox_xywh, prediction.bbox_xywh
                        )
                        guard["enabled"] = self.conflict_guard_enabled
                        if self.conflict_guard_enabled and guard["veto"]:
                            decision = dict(
                                type="commit_rejected",
                                accepted=False,
                                confirmed=False,
                                source_frame=source,
                                delivery_frame=frame,
                                propagation=replay,
                                main_box_before=list(main.bbox_xywh),
                                current_box=list(prediction.bbox_xywh),
                                startup_guard=guard,
                                reason="confident_main_conflict",
                            )
                            self.log.append(decision)
                            self.active = False
                            self.status = "confident_main_conflict"
                            return main, decision
                        # Commit only after independent observations agree and current-frame propagation succeeds.
                        self.fast.tracker = candidate
                        decision = dict(
                            type="confirmation",
                            accepted=True,
                            confirmed=True,
                            source_frame=source,
                            source_box=evidence["source_box"],
                            delivery_frame=frame,
                            current_box=list(prediction.bbox_xywh),
                            main_box_before=list(main.bbox_xywh),
                            startup_guard=guard,
                            pair_iou=evidence["pair_iou"],
                            confirmation_source_frames=evidence["pair_frames"],
                            confirmation_elapsed_seconds=time.perf_counter()
                            - self.started,
                            propagation=replay,
                        )
                        self.log.append(decision)
                        self.confirmation = decision
                        self.active = False
                        self.status = "confirmed"
                        return prediction, decision
                    decision = dict(
                        type="commit_rejected",
                        accepted=False,
                        confirmed=False,
                        source_frame=source,
                        delivery_frame=frame,
                        propagation=replay,
                    )
                    self.log.append(decision)
                    self.active = False
                    self.status = "current_propagation_invalid"
                elif self.consensus.exhausted:
                    self.active = False
                    self.status = "no_consistent_pair"
        if self.active and self.pending is None:
            if self.target_index < len(self.targets):
                source = self.targets[self.target_index]
                if source >= self.count:
                    self.active = False
                    self.status = "sequence_too_short"
                elif frame >= source:
                    request_id = self.worker.submit(
                        self.sequence,
                        source,
                        self.cache.image(source),
                        self.language,
                        [None] * 6,
                    )
                    self.pending = dict(request_id=request_id, source_frame=source)
                    self.target_index += 1
                    self.extra_calls += 1
                    self.log.append(
                        dict(
                            type="request",
                            request_id=request_id,
                            source_frame=source,
                            requested_at_frame=frame,
                            memory_empty=True,
                            reason="startup_independent_text",
                        )
                    )
            else:
                self.active = False
                self.status = "budget_exhausted"
        return main, decision

    def finish(self):
        if self.pending is not None:
            # EOF replies are diagnostic only: never rewrite an already emitted frame.
            result = self.worker.poll(block=True)
            self.log.append(
                dict(
                    type="eof_discarded",
                    source_frame=self.pending["source_frame"],
                    request_id=self.pending["request_id"],
                    response=result,
                )
            )
            self.pending = None
            self.status = "response_after_eof"
        elif self.active:
            self.status = "unconfirmed_at_eof"
        self.active = False

    def summary(self):
        confirmation = self.confirmation or {}
        return dict(
            startup_enabled=self.enabled,
            initial_dual_iou=self.initial_dual_iou,
            startup_conflict_guard_enabled=self.conflict_guard_enabled,
            startup_extra_calls=self.extra_calls,
            startup_observations=self.observations,
            startup_confirmed=self.confirmation is not None,
            startup_status=self.status,
            confirmation_source_frame=confirmation.get("source_frame"),
            confirmation_frame=confirmation.get("delivery_frame"),
            confirmation_elapsed_seconds=confirmation.get(
                "confirmation_elapsed_seconds"
            ),
        )
