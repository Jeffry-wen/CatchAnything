"""Preserve startup decisions and add actual slow-input provenance to observations."""

from inference.system.startup_base import (
    StartupController as BaseStartupController,
    text_initialization,
)


class StartupController(BaseStartupController):
    def _observe_log(self, result, delivery_frame, *, initial=False):
        row = super()._observe_log(result, delivery_frame, initial=initial)
        row["input_memory_audit"] = result["input_memory_audit"]
        return row
