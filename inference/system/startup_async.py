"""Three async no-memory observations; max dual-head IoU selects the text M1.
No annotation access. Main tracker stays untouched until selection completes.
"""

import time
from inference.system.startup_full import StartupController as Base, text_initialization
from inference.system.startup_consensus import propagate_candidate, valid_box


def select_observation(observations):
    eligible = [
        o
        for o in observations
        if o.get("dual_iou") is not None
        and valid_box(o.get("text_box"))
        and valid_box(o.get("continuous_box"))
        and o["raw_prediction"].get("ar_status") != "valid_none"
    ]
    return (
        max(eligible, key=lambda o: (o["dual_iou"], -o["source_frame"]))
        if eligible
        else None
    )


class StartupController(Base):
    def begin(self, initial, image, frame, started):
        # Preserve baseline warmup but do not invoke temporal-consensus tracking.
        self.started = started
        self.initial_frame = frame
        self.initial_dual_iou = None
        self.enabled = self.active = self.arm == "cold_all"
        self.status = "collecting_dual_heads" if self.enabled else "not_requested"
        self._observe_log(initial, frame, initial=True)
        self.initial_dual_iou = self.observations[0]["dual_iou"]
        if self.enabled:
            self.cache.add(frame, image)
            self.targets = [frame + 5, frame + 10]
            self.target_index = 0

    def observation_image(self, frame):
        return self.cache.image(frame)

    def _commit(self, frame, image, main):
        selected = select_observation(self.observations)
        self.active = False
        if selected is None:
            self.status = "no_valid_dual_head_keep_initial"
            decision = dict(
                type="selection_rejected",
                accepted=False,
                reason=self.status,
                delivery_frame=frame,
            )
            self.log.append(decision)
            return main, decision
        source = selected["source_frame"]
        box = selected["text_box"]
        candidate, prediction, replay = propagate_candidate(
            self.fast,
            source,
            self.observation_image(source),
            box,
            frame,
            image,
            self.cache,
        )
        if candidate is None:
            self.status = "current_propagation_invalid"
            decision = dict(
                type="commit_rejected",
                accepted=False,
                source_frame=source,
                source_box=box,
                delivery_frame=frame,
                propagation=replay,
            )
            self.log.append(decision)
            return main, decision
        self.fast.tracker = candidate
        decision = dict(
            type="confirmation",
            accepted=True,
            confirmed=True,
            source_frame=source,
            source_box=list(box),
            delivery_frame=frame,
            current_box=list(prediction.bbox_xywh),
            main_box_before=list(main.bbox_xywh),
            selected_dual_iou=selected["dual_iou"],
            selection_policy="max_dual_head_iou_text_box",
            observation_source_frames=[o["source_frame"] for o in self.observations],
            confirmation_elapsed_seconds=time.perf_counter() - self.started,
            propagation=replay,
        )
        self.confirmation = decision
        self.status = "confirmed"
        self.log.append(decision)
        return prediction, decision

    def step(self, frame, image, main):
        if not self.active:
            return main, None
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
                self._observe_log(text_initialization(response), frame)
                self.pending = None
                if len(self.observations) == 3:
                    return self._commit(frame, image, main)
        if self.pending is None and self.target_index < len(self.targets):
            source = self.targets[self.target_index]
            if source >= self.count:
                self.active = False
                self.status = "sequence_too_short_keep_initial"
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
                        reason="startup_dual_head_selection",
                    )
                )
        return main, None

    def summary(self):
        return dict(
            super().summary(),
            startup_selection_policy="max_dual_head_iou_text_box",
            startup_selection_waits_for_all_three=True,
            selected_dual_iou=(self.confirmation or {}).get("selected_dual_iou"),
        )
