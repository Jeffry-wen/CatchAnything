"""Online memory adapter. Pool only admitted frames, never probe outputs."""

import numpy as np
from .hierarchical_memory import HierarchicalMemoryBank
from .lorat_runtime import LoRATRuntime


class LocalTrackerMemoryRuntime(LoRATRuntime):
    def load(self):
        super().load()
        if getattr(self, "_roi_hook", None) is not None:
            return
        from .lorat_adapter import _load_shared_model

        self._capture_enabled = False
        self._roi_inputs = None

        def hook(module, inputs, output):
            if self._capture_enabled:
                self._roi_inputs = (inputs[0].detach(), output)

        self._roi_hook = _load_shared_model(
            self.params
        ).model.head.register_forward_hook(hook)

    def track(self, image_rgb, frame_idx):
        self._roi_inputs = None
        self._capture_enabled = True
        try:
            result = super().track(image_rgb, frame_idx)
            graph = getattr(self.tracker, "cuda_graph", None)
            if graph is not None and self.tracker.cuda_graph_enabled:
                self._roi_inputs = graph.roi_inputs
        finally:
            self._capture_enabled = False
        self._roi_frame = frame_idx
        return result

    def roi_feature(self, frame_idx):
        import torch

        if self._roi_inputs is None or frame_idx != self._roi_frame:
            raise RuntimeError("Missing same-frame main-tracker feature")
        features, output = self._roi_inputs
        with torch.no_grad():
            scores = output["score_map"].float().sigmoid().flatten(1)
            h, w = output["score_map"].shape[1:]
            key = (h, w, scores.device)
            cached = getattr(self, "_roi_geometry", None)
            if (
                not getattr(self, "cache_roi_geometry", False)
                or cached is None
                or cached[0] != key
            ):
                window = torch.outer(
                    torch.hann_window(h, periodic=False, device=scores.device),
                    torch.hann_window(w, periodic=False, device=scores.device),
                ).flatten()
                yy, xx = torch.meshgrid(
                    torch.arange(h, device=scores.device),
                    torch.arange(w, device=scores.device),
                    indexing="ij",
                )
                x, y = xx.flatten() / w, yy.flatten() / h
                if getattr(self, "cache_roi_geometry", False):
                    self._roi_geometry = (key, window, x, y)
            else:
                _, window, x, y = cached
            penalty = self.params.window_penalty
            idx = ((1 - penalty) * scores + penalty * window).argmax(1)[0]
            box = output["boxes"].reshape(1, -1, 4)[0, idx].float()
            area = (
                torch.minimum(x + 1 / w, box[2]) - torch.maximum(x, box[0])
            ).clamp_min(0) * (
                torch.minimum(y + 1 / h, box[3]) - torch.maximum(y, box[1])
            ).clamp_min(0)
            mass = area.sum()
            roi = (features[0].float() * area[:, None]).sum(0) / mass.clamp_min(1e-12)
            roi = torch.where(mass > 0, roi, features[0, idx].float())
            return torch.nn.functional.normalize(roi, dim=0).cpu().numpy()

    def close(self):
        if getattr(self, "_roi_hook", None) is not None:
            self._roi_hook.remove()
            self._roi_hook = None
        self._roi_inputs = None
        self._roi_geometry = None


class HierarchicalMemoryRuntime:
    requires_dense_updates = True

    def __init__(
        self,
        fast_tracker,
        threshold=0.8,
        cache_images_in_memory=False,
        long_guard="baseline",
        reset_policy="clear",
    ):
        self.fast_tracker = fast_tracker
        self.long_guard = long_guard
        if reset_policy not in ("clear", "keep3", "replace2"):
            raise ValueError("unsupported reset policy")
        if reset_policy != "clear":
            if long_guard != "baseline":
                raise ValueError(
                    "retained short experiment requires baseline long guard"
                )
            from .retained_short_memory import RetainedShortBank

            self.bank = RetainedShortBank(
                reset_policy=reset_policy,
                threshold=threshold,
                margin=0.01,
                fill_empty=True,
            )
        elif long_guard == "baseline":
            self.bank = HierarchicalMemoryBank(
                threshold=threshold, margin=0.01, fill_empty=True
            )
        else:
            raise ValueError("Unsupported long-term memory policy")
        self.cache_images_in_memory = cache_images_in_memory
        self.images = {}
        self.image_cache_keys = {}

    def _cache(self, t, rgb):
        if self.cache_images_in_memory:
            if t in self.frames():
                from inference.cuda_jpeg_reader import CudaRGB

                if getattr(
                    self.fast_tracker, "lazy_memory_images", False
                ) and isinstance(rgb, CudaRGB):
                    self.images[t] = rgb
                else:
                    self.images[t] = np.ascontiguousarray(rgb).copy()
                    if getattr(self.fast_tracker, "immutable_memory_images", False):
                        self.images[t].flags.writeable = False
                if getattr(self.fast_tracker, "stable_memory_cache", False):
                    from uuid import uuid4

                    self.image_cache_keys[t] = uuid4().hex
            self.images = {k: v for k, v in self.images.items() if k in self.frames()}
            self.image_cache_keys = {
                k: v for k, v in self.image_cache_keys.items() if k in self.images
            }

    def initialize(
        self, *, image_path, image_rgb, bbox_xywh, confidence=1.0, frame_idx=0
    ):
        self.bank.initialize(bbox_xywh, image_path, confidence, frame_idx=frame_idx)
        self._cache(frame_idx, image_rgb)
        return dict(
            action="initialize",
            reason="fixed_anchor",
            policy_revision=self.bank.POLICY_REVISION,
            long_guard=self.long_guard,
            confidence_threshold=self.bank.threshold,
            coverage_margin=self.bank.margin,
            fill_empty=True,
        )

    def on_reset(self):
        self.bank.reset()
        self.images = {k: v for k, v in self.images.items() if k in self.frames()}
        self.image_cache_keys = {
            k: v for k, v in self.image_cache_keys.items() if k in self.images
        }

    def update(self, *, frame_idx, image_path, image_rgb, bbox_xywh, confidence):
        x, y, w, h = bbox_xywh
        ih, iw = image_rgb.shape[:2]
        if min(x + w, iw) <= max(x, 0) or min(y + h, ih) <= max(y, 0):
            confidence = 0.0
        result = self.bank.update(
            frame_idx,
            bbox_xywh,
            confidence,
            lambda: self.fast_tracker.roi_feature(frame_idx),
            image_path,
        )
        self._cache(frame_idx, image_rgb)
        return result

    def slots(self):
        self.image_cache_keys = {
            k: v for k, v in self.image_cache_keys.items() if k in self.images
        }
        items = self.bank.slots()
        if self.cache_images_in_memory:
            for x in items:
                if x is not None:
                    x.image_rgb = self.images[x.frame_idx]
                    if x.frame_idx in self.image_cache_keys:
                        x.image_cache_key = self.image_cache_keys[x.frame_idx]
        return items

    def frames(self):
        return self.bank.frames()

    def scores(self):
        return [x.memory_score if x else None for x in self.slots()]

    def payload(self):
        return [
            None
            if x is None
            else dict(
                frame_idx=x.frame_idx,
                image_path=x.image_path,
                bbox_xywh=x.bbox_xywh,
                confidence=x.confidence,
                memory_score=x.memory_score,
                template_epoch=x.epoch,
            )
            for x in self.slots()
        ]
