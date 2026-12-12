"""Native Local Tracker. Main and candidate graphs have independent buffers."""

from pathlib import Path

from inference.core.slow_fast_sys.lorat_adapter import (
    LoRATTracker,
    _load_shared_model,
)
from inference.core.slow_fast_sys.memory_runtime import LocalTrackerMemoryRuntime


class NativeAllLoRARuntime(LocalTrackerMemoryRuntime):
    def __init__(self, checkpoint, handoff_acceleration=True):
        super().__init__()
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        if Path(self.params.weight_path).resolve() != self.checkpoint:
            raise ValueError(
                "CatchAnything must load its native merged checkpoint as LORAT_WEIGHT_PATH"
            )
        if self.params.variant != "L-378":
            raise ValueError("CatchAnything requires the LoRAT-L-378 architecture")
        self.handoff_acceleration = handoff_acceleration
        self.params.fused_preprocess = handoff_acceleration
        self.bridge_enabled = self.uses_conditioned_head = False
        self._shared_graph = None
        self.selected = None
        self.sequence = None
        self._main_track_calls = 0

    def load(self):
        bundle = _load_shared_model(self.params)
        if bundle.model.embed_dim != 1024 or len(bundle.model.blocks) != 24:
            raise ValueError("Expected LoRAT-L-378 with 24 blocks and dimension 1024")
        if any("bridge" in name for name, _ in bundle.model.named_modules()):
            raise ValueError("CatchAnything must use the native head without a bridge")
        bundle.model.eval().requires_grad_(False)
        self.device = bundle.device
        LocalTrackerMemoryRuntime.load(self)

    def track(self, image_rgb, frame_idx):
        if self.handoff_acceleration:
            self.tracker.cuda_graph_enabled = True
            self.tracker.cuda_graph = self._shared_graph
        result = super().track(image_rgb, frame_idx)
        if self.handoff_acceleration:
            self._shared_graph = self.tracker.cuda_graph
            self.tracker.cuda_graph_enabled = False
        self._main_track_calls += 1
        return result

    def begin_sequence(self, sequence):
        self.sequence = sequence
        self.selected = None

    def select_slow_context(self, result):
        if result["sequence"] != self.sequence:
            raise ValueError("Cross-sequence slow result")
        # A merged native model has no tracker-query conditioning state.

    def create_candidate_tracker(self):
        return LoRATTracker(self.params, "tnl2k")

    def _initialize_state(self, image_rgb, bbox_xywh):
        self.tracker = self.create_candidate_tracker()
        return super()._initialize_state(image_rgb, bbox_xywh)

    def diagnostics(self):
        return dict(
            variant="catchanything",
            checkpoint=str(self.checkpoint),
            checkpoint_format="official_lorat_native_merged_state_dict_v1",
            backend="native",
            bridge_enabled=False,
            uses_conditioned_head=False,
            handoff_acceleration=self.handoff_acceleration,
            main_execution="cuda_graph" if self.handoff_acceleration else "eager",
            candidate_execution="eager",
            candidate_graph=False,
            graph_roles=["main"] if self._shared_graph is not None else [],
            cache_roi_geometry=bool(getattr(self, "cache_roi_geometry", False)),
            main_track_calls=self._main_track_calls,
        )
