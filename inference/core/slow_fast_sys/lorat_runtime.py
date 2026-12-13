"""LoRAT-L runtime with an explicit slow-model reset operation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class FastPrediction:
    bbox_xywh: list[float]
    confidence: float
    seconds: float


class LoRATRuntime:
    """Thin wrapper around the official local LoRAT-L tracker."""

    def __init__(self, allow_cpu: bool = False) -> None:
        import torch

        from .lorat_parameters import parameters, validate_assets
        from .lorat_adapter import LoRATTracker

        params = parameters()
        validate_assets(params)
        params.allow_cpu = bool(allow_cpu)
        params.use_amp = bool(torch.cuda.is_available())
        params.torch_dtype = "float32"
        params.amp_dtype = "float16"
        self.params = params
        self.tracker = LoRATTracker(params, "tnl2k")
        self.initialized = False
        self._anchor_template = None
        self._anchor_template_image_mean = None
        self._anchor_template_mask = None

    def load(self) -> None:
        """Eagerly load LoRAT weights before the formal inference timer."""

        from .lorat_adapter import _load_shared_model

        _load_shared_model(self.params)

    def initialize(
        self, image_rgb: np.ndarray, bbox_xywh: Sequence[float]
    ) -> FastPrediction:
        prediction = self._initialize_state(image_rgb, bbox_xywh)
        # Keep an immutable reference template for candidate verification.
        # ``LoRATTracker.initialize`` replaces these tensors instead of
        # modifying them in-place, so subsequent resets cannot mutate M1.
        self._anchor_template = self.tracker.template
        self._anchor_template_image_mean = self.tracker.template_image_mean
        self._anchor_template_mask = self.tracker.template_mask
        return prediction

    def _initialize_state(
        self, image_rgb: np.ndarray, bbox_xywh: Sequence[float]
    ) -> FastPrediction:
        started = time.perf_counter()
        output = self.tracker.initialize(
            image_rgb,
            {"init_bbox": [float(value) for value in bbox_xywh[:4]]},
        )
        elapsed = time.perf_counter() - started
        self.initialized = True
        return FastPrediction(
            bbox_xywh=[float(value) for value in output["target_bbox"]],
            confidence=1.0,
            seconds=elapsed,
        )

    def reset(
        self, image_rgb: np.ndarray, bbox_xywh: Sequence[float]
    ) -> FastPrediction:
        """Rebuild LoRAT template/search state from the slow-model box."""

        if not self.initialized:
            raise RuntimeError("LoRAT must be initialized before reset")
        # A periodic reset updates the active template but must not overwrite
        # the fixed first-frame identity template used by ``probe_anchor``.
        return self._initialize_state(image_rgb, bbox_xywh)

    def reset_geometry(self, bbox_xywh: Sequence[float]) -> FastPrediction:
        """Correct search position/scale without changing any template tensors."""
        from .lorat_adapter import _as_xyxy_from_xywh

        if not self.initialized:
            raise RuntimeError("LoRAT must be initialized before geometry reset")
        started = time.perf_counter()
        box = [float(v) for v in bbox_xywh]
        self.tracker.state_xyxy = _as_xyxy_from_xywh(box)
        self.tracker.cropping_provider.initialize(self.tracker.state_xyxy)
        return FastPrediction(box, 1.0, time.perf_counter() - started)

    def probe_anchor(
        self,
        image_rgb: np.ndarray,
        bbox_xywh: Sequence[float],
        frame_idx: int,
    ) -> FastPrediction:
        """Match fixed M1 around a proposed slow-model box without mutation.

        The proposed box defines only the search centre/scale.  Template,
        template mask, and padding colour all come from the first-frame target.
        This gives a cheap identity-consistency score and a LoRAT-refined box
        while leaving the active fast tracker untouched.
        """

        if not self.initialized or self._anchor_template is None:
            raise RuntimeError("LoRAT must be initialized before anchor probing")
        started = time.perf_counter()
        output = self._probe_with_template(
            image_rgb=image_rgb,
            bbox_xywh=bbox_xywh,
            frame_idx=frame_idx,
            template=self._anchor_template,
            template_image_mean=self._anchor_template_image_mean,
            template_mask=self._anchor_template_mask,
        )
        return FastPrediction(
            bbox_xywh=[float(value) for value in output["target_bbox"]],
            confidence=float(output["best_score"]),
            seconds=time.perf_counter() - started,
        )

    def _probe_with_template(
        self,
        *,
        image_rgb: np.ndarray,
        bbox_xywh: Sequence[float],
        frame_idx: int,
        template,
        template_image_mean,
        template_mask,
    ):
        from .lorat_adapter import LoRATTracker

        probe = LoRATTracker(self.params, "tnl2k")
        # Initialize only the candidate-centred crop provider/state.  This path
        # performs no network forward; its candidate template is immediately
        # replaced by the immutable first-frame identity template below.
        probe.initialize(
            image_rgb,
            {"init_bbox": [float(value) for value in bbox_xywh[:4]]},
        )
        probe.template = template
        probe.template_image_mean = template_image_mean
        probe.template_mask = template_mask
        return probe.track(image_rgb, {"frame_index": int(frame_idx)})

    def probe_reference(
        self,
        *,
        reference_image_rgb: np.ndarray,
        reference_bbox_xywh: Sequence[float],
        current_image_rgb: np.ndarray,
        candidate_bbox_xywh: Sequence[float],
        frame_idx: int,
    ) -> FastPrediction:
        """Probe a candidate with one explicit memory-frame template."""

        from .lorat_adapter import LoRATTracker

        started = time.perf_counter()
        reference = LoRATTracker(self.params, "tnl2k")
        reference.initialize(
            reference_image_rgb,
            {"init_bbox": [float(value) for value in reference_bbox_xywh[:4]]},
        )
        output = self._probe_with_template(
            image_rgb=current_image_rgb,
            bbox_xywh=candidate_bbox_xywh,
            frame_idx=frame_idx,
            template=reference.template,
            template_image_mean=reference.template_image_mean,
            template_mask=reference.template_mask,
        )
        return FastPrediction(
            bbox_xywh=[float(value) for value in output["target_bbox"]],
            confidence=float(output["best_score"]),
            seconds=time.perf_counter() - started,
        )

    def track(self, image_rgb: np.ndarray, frame_idx: int) -> FastPrediction:
        if not self.initialized:
            raise RuntimeError("LoRAT must be initialized before track")
        started = time.perf_counter()
        output = self.tracker.track(image_rgb, {"frame_index": int(frame_idx)})
        elapsed = time.perf_counter() - started
        return FastPrediction(
            bbox_xywh=[float(value) for value in output["target_bbox"]],
            confidence=float(output["best_score"]),
            seconds=elapsed,
        )


__all__ = ["FastPrediction", "LoRATRuntime"]
