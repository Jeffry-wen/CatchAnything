"""CatchAnything: synchronous no-memory startup at fixed offsets 0/5/10.
Only startup changes. No GT inputs; inherited selection/propagation and M1 commit.
"""

import time
from inference.system.startup_async import (
    StartupController as Base,
    text_initialization,
    select_observation,
)


def interval_for(count, variant):
    if count < 1:
        raise ValueError("Empty original sequence")
    if variant != "sync_fixed5":
        raise ValueError(variant)
    return 5


class StartupController(Base):
    variant = "sync_fixed5"

    def __init__(self, *args, original_count=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.original_count = self.count if original_count is None else original_count
        self.interval = interval_for(self.original_count, self.variant)
        self.block_seconds = 0.0

    def begin(self, initial, image, frame, started):
        super().begin(initial, image, frame, started)
        if self.enabled:
            self.targets = [frame + self.interval, frame + 2 * self.interval]

    def step(self, frame, image, main):
        if not self.active:
            return main, None
        if self.pending is not None:
            raise RuntimeError("Startup request escaped synchronous wait")
        if self.target_index >= len(self.targets):
            return main, None
        source = self.targets[self.target_index]
        if source >= self.count:
            self.active = False
            self.status = "sequence_too_short_keep_initial"
            return main, None
        if frame < source:
            return main, None
        if frame != source:
            raise RuntimeError("Skipped synchronous startup source frame")
        request_id = self.worker.submit(
            self.sequence, source, self.cache.image(source), self.language, [None] * 6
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
                reason="startup_sync_fixed5",
                variant=self.variant,
            )
        )
        started = time.perf_counter()
        response = self.worker.poll(block=True)
        elapsed = time.perf_counter() - started
        self.block_seconds += elapsed
        if response is None or (
            response["sequence"],
            response["frame"],
            response["id"],
        ) != (self.sequence, source, request_id):
            raise RuntimeError("Missing/stale synchronous startup response")
        observation = self._observe_log(text_initialization(response), frame)
        observation.update(synchronous_wait=True, blocking_seconds=elapsed)
        self.pending = None
        if len(self.observations) == 3:
            return self._commit(frame, image, main)
        return main, dict(
            type="startup_sync_observation",
            accepted=False,
            source_frame=source,
            delivery_frame=frame,
            blocking_seconds=elapsed,
        )

    def summary(self):
        return dict(
            super().summary(),
            startup_execution="synchronous",
            startup_variant=self.variant,
            startup_fraction=None,
            startup_interval_frames=self.interval,
            startup_gap_bounds=[5, 5],
            startup_schedule_original_frames=self.original_count,
            startup_block_seconds=self.block_seconds,
        )
