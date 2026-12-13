"""Portable LoRAT bridge adapted from UVLTrack's local LoRAT wrapper.

Only the wrapper is included here. Install the pinned official LoRAT checkout
and the released Local Tracker checkpoint as documented in docs/INSTALL.md.
The upstream project license and local wrapper provenance are in THIRD_PARTY.md.
"""

import os
import sys
from dataclasses import dataclass
from typing import Tuple

import numpy as np


_MODEL_CACHE = {}


@dataclass
class _LoRATBundle:
    model: object
    post_process: object
    normalize: object
    device: object
    dtype: object
    use_amp: bool
    amp_dtype: object


def _as_xyxy_from_xywh(bbox):
    x, y, w, h = [float(v) for v in bbox]
    return np.array([x, y, x + max(0.0, w), y + max(0.0, h)], dtype=np.float64)


def _as_xywh_from_xyxy(bbox):
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return [float(x1), float(y1), float(max(1.0, x2 - x1)), float(max(1.0, y2 - y1))]


def _image_size(image) -> Tuple[int, int]:
    return int(image.shape[1]), int(image.shape[0])


def _image_to_tensor(image, device):
    import torch

    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(
            "LoRAT expects an RGB HxWx3 image, got shape {}".format(arr.shape)
        )
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).to(
        device=device, dtype=torch.float32
    )


def _torch_dtype(name, device):
    import torch

    name = str(name or "float16").lower()
    if device.type == "cpu":
        return torch.float32
    if name in ("float16", "fp16", "half"):
        return torch.float16
    if name in ("bfloat16", "bf16"):
        return torch.bfloat16
    if name in ("float32", "fp32"):
        return torch.float32
    raise ValueError(
        "Unsupported LORAT_TORCH_DTYPE '{}'. Use float16, bfloat16, or float32.".format(
            name
        )
    )


def _ensure_lorat_imports(lorat_root):
    lorat_root = os.path.abspath(os.path.expanduser(os.path.expandvars(lorat_root)))
    if lorat_root not in sys.path:
        sys.path.insert(0, lorat_root)


def _lorat_config(params):
    config = {
        "type": "LoRAT",
        "common": {
            "template_size": list(params.template_size),
            "search_region_size": list(params.search_region_size),
            "template_feat_size": list(params.template_feat_size),
            "search_region_feat_size": list(params.search_region_feat_size),
            "response_map_size": list(params.response_map_size),
            "interpolation_mode": params.interpolation_mode,
            "interpolation_align_corners": params.interpolation_align_corners,
            "normalization": params.normalization,
        },
        "model": {
            "type": "dinov2",
            "backbone": {
                "type": "DINOv2",
                "parameters": {
                    "name": getattr(params, "backbone_name", "ViT-B/14"),
                    "acc": "default",
                },
            },
            "lora": {
                "r": 64,
                "alpha": 64,
                "dropout": 0.0,
                "use_rslora": False,
            },
        },
    }
    drop_path_rate = getattr(params, "backbone_drop_path_rate", None)
    if drop_path_rate is not None:
        config["model"]["backbone"]["parameters"]["drop_path_rate"] = float(
            drop_path_rate
        )
    return config


def full_image_search_params(image_size, output_size):
    """Fit the entire current image into the search tensor, preserving aspect ratio."""
    image_size = np.asarray(image_size, dtype=np.float64)
    output_size = np.asarray(output_size, dtype=np.float64)
    scale = np.repeat(np.min(output_size / image_size), 2)
    translation = (output_size - 1) / 2 - (image_size - 1) / 2 * scale
    return np.stack((scale, translation))


def _load_state_dict(path):
    try:
        from safetensors.torch import load_file

        return load_file(path, device="cpu")
    except Exception:
        import torch

        try:
            return torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            return torch.load(path, map_location="cpu")


def _load_shared_model(params):
    import torch

    _ensure_lorat_imports(params.lorat_root)

    if torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
    elif getattr(params, "allow_cpu", False):
        device = torch.device("cpu")
    else:
        raise RuntimeError(
            "CUDA is required for LoRAT eval. Set LORAT_ALLOW_CPU=1 only for debugging."
        )

    dtype = _torch_dtype(params.torch_dtype, device)
    use_amp = bool(getattr(params, "use_amp", False)) and device.type == "cuda"
    amp_dtype = _torch_dtype(getattr(params, "amp_dtype", "float16"), device)
    cache_key = (
        os.path.abspath(os.path.expanduser(os.path.expandvars(params.lorat_root))),
        os.path.abspath(os.path.expanduser(os.path.expandvars(params.weight_path))),
        str(device),
        str(dtype),
        bool(use_amp),
        str(amp_dtype),
        params.backbone_name,
        params.backbone_drop_path_rate,
        tuple(params.template_feat_size),
        tuple(params.search_region_feat_size),
    )
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    from trackit.models import ModelImplementationSuggestions
    from trackit.models.methods.LoRAT.builder import build_LoRAT_model
    from trackit.core.transforms.dataset_norm_stats import (
        get_dataset_norm_stats_transform,
    )
    from trackit.runners.evaluation.distributed.tracker_evaluator.components.post_process.builder import (
        build_post_process,
    )

    config = _lorat_config(params)
    model = build_LoRAT_model(
        config,
        ModelImplementationSuggestions(
            device=device,
            dtype=dtype,
            torch_jit_trace_compatible=False,
            optimize_for_inference=True,
            load_pretrained=True,
        ),
    )
    state_dict = _load_state_dict(cache_key[1])
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if unexpected:
        raise RuntimeError("Unexpected LoRAT checkpoint keys: {}".format(unexpected))
    print(
        "LoRAT loaded weight: {} (missing keys: {}, dtype: {}, amp: {}, amp dtype: {}, device: {})".format(
            cache_key[1], len(missing), dtype, use_amp, amp_dtype, device
        )
    )
    model.to(device=device, dtype=dtype)
    model.eval()

    post_process = build_post_process(
        {"type": "box_with_score_map", "window_penalty": params.window_penalty},
        config["common"],
        device,
    )
    post_process.start()
    normalize = get_dataset_norm_stats_transform(params.normalization, inplace=True)

    bundle = _LoRATBundle(
        model=model,
        post_process=post_process,
        normalize=normalize,
        device=device,
        dtype=dtype,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
    )
    _MODEL_CACHE[cache_key] = bundle
    return bundle


class LoRATTracker:
    def __init__(self, params, dataset_name):
        self.params = params
        self.dataset_name = dataset_name
        self.state_xyxy = None
        self.template = None
        self.template_image_mean = None
        self.template_mask = None
        self.cropping_provider = None
        self.frame_id = 0
        self.cuda_graph = None
        self.image_uploader = None
        self.cuda_graph_enabled = False

    def initialize(self, image, info: dict):
        _ensure_lorat_imports(self.params.lorat_root)

        from trackit.core.operator.numpy.bbox.utility.image import (
            bbox_clip_to_image_boundary_,
        )
        from trackit.core.utils.siamfc_cropping import (
            apply_siamfc_cropping,
            get_siamfc_cropping_params,
        )
        from trackit.runners.evaluation.common.siamfc_search_region_cropping_params_provider.simple import (
            SiamFCCroppingParameterSimpleProvider,
        )

        bundle = _load_shared_model(self.params)
        width, height = _image_size(image)
        image_size = np.array((width, height), dtype=np.float64)
        init_xyxy = _as_xyxy_from_xywh(info.get("init_bbox"))
        bbox_clip_to_image_boundary_(init_xyxy, image_size)
        self.state_xyxy = init_xyxy
        self.frame_id = 0

        image_tensor = self._upload_image(image, bundle)
        template_params = get_siamfc_cropping_params(
            self.state_xyxy,
            float(self.params.template_area_factor),
            np.array(self.params.template_size, dtype=np.int32),
        )
        template, image_mean, template_params = apply_siamfc_cropping(
            image_tensor,
            np.array(self.params.template_size, dtype=np.int32),
            template_params,
            self.params.interpolation_mode,
            self.params.interpolation_align_corners,
        )
        template = template.unsqueeze(0) / 255.0
        bundle.normalize(template)
        self.template = template.to(dtype=bundle.dtype)
        self.template_image_mean = image_mean
        self.template_mask = self._build_template_mask(
            self.state_xyxy, template_params, bundle.device
        )

        self.cropping_provider = SiamFCCroppingParameterSimpleProvider(
            float(self.params.search_area_factor),
            min_object_size=float(self.params.min_object_size),
        )
        self.cropping_provider.initialize(self.state_xyxy)
        return {"target_bbox": _as_xywh_from_xyxy(self.state_xyxy)}

    def track(self, image, info: dict = None):
        _ensure_lorat_imports(self.params.lorat_root)

        import torch
        from trackit.core.operator.numpy.bbox.format import bbox_xyxy_to_xywh
        from trackit.core.operator.numpy.bbox.utility.image import (
            bbox_clip_to_image_boundary_,
        )
        from trackit.core.operator.numpy.bbox.validity import bbox_is_valid
        from trackit.core.utils.siamfc_cropping import (
            apply_siamfc_cropping,
            apply_siamfc_cropping_to_boxes,
            reverse_siamfc_cropping_params,
        )

        bundle = _load_shared_model(self.params)
        self.frame_id += 1
        width, height = _image_size(image)
        image_size = np.array((width, height), dtype=np.float64)
        if info is not None and info.get("full_image_search", False):
            search_params = full_image_search_params(
                image_size, self.params.search_region_size
            )
        else:
            search_params = self.cropping_provider.get(
                np.array(self.params.search_region_size, dtype=np.int32)
            )
        if getattr(self.params, "fused_preprocess", False):
            from .fused_preprocess import fused_search

            if (
                bundle.device.type != "cuda"
                or self.params.interpolation_mode != "bilinear"
                or self.params.interpolation_align_corners
                or self.params.normalization != "imagenet"
            ):
                raise ValueError(
                    "Fused preprocessing requires CUDA bilinear half-pixel ImageNet"
                )
            # Initialization has already created the owned uploader and padding mean.
            pixels = self.image_uploader.upload_bytes(image)
            try:
                search, search_params = fused_search(
                    pixels,
                    self.params.search_region_size,
                    search_params,
                    self.template_image_mean,
                )
            finally:
                self.image_uploader.mark_consumed()
            search = search.to(dtype=bundle.dtype)
        else:
            image_tensor = self._upload_image(image, bundle)
            search, _, search_params = apply_siamfc_cropping(
                image_tensor,
                np.array(self.params.search_region_size, dtype=np.int32),
                search_params,
                self.params.interpolation_mode,
                self.params.interpolation_align_corners,
                self.template_image_mean,
            )
            search = search.unsqueeze(0) / 255.0
            bundle.normalize(search)
            search = search.to(dtype=bundle.dtype)

        if self.cuda_graph_enabled and bundle.device.type == "cuda":
            from .lorat_graph import LoRATGraph

            inputs = (self.template, search, self.template_mask)
            if self.cuda_graph is None:
                self.cuda_graph = LoRATGraph(
                    bundle,
                    inputs,
                    compile_model=getattr(self.params, "compile_model", False),
                    tensorrt_engine=getattr(self.params, "tensorrt_engine", None),
                    checkpoint=self.params.weight_path,
                )
            processed = self.cuda_graph(inputs)
        else:
            processed = self._forward(bundle, search)

        if "packed" in processed:
            packed = processed["packed"].detach().cpu().numpy()
            pred_box, pred_score = packed[:4], float(packed[4])
        else:
            pred_box = (
                processed["box"]
                .detach()
                .to(dtype=torch.float64, device="cpu")
                .numpy()[0]
            )
            pred_score = float(
                processed["confidence"].detach().float().cpu().numpy()[0]
            )
        pred_box = apply_siamfc_cropping_to_boxes(
            pred_box, reverse_siamfc_cropping_params(search_params)
        )
        bbox_clip_to_image_boundary_(pred_box, image_size)
        if bbox_is_valid(pred_box):
            self.state_xyxy = pred_box.astype(np.float64, copy=True)
            self.cropping_provider.update(pred_score, self.state_xyxy, image_size)

        return {
            "target_bbox": bbox_xyxy_to_xywh(self.state_xyxy).tolist(),
            "best_score": pred_score,
        }

    def _upload_image(self, image, bundle):
        if bundle.device.type != "cuda" or not getattr(
            self.params, "fused_preprocess", False
        ):
            return _image_to_tensor(image, bundle.device)
        if self.image_uploader is None:
            from .image_upload import ImageUploader

            self.image_uploader = ImageUploader(bundle.device)
        return self.image_uploader(image)

    def _forward(self, bundle, search):
        import torch

        with (
            torch.inference_mode(),
            torch.autocast(
                device_type=bundle.device.type,
                dtype=bundle.amp_dtype,
                enabled=bundle.use_amp,
            ),
        ):
            outputs = bundle.model(self.template, search, self.template_mask)
            return bundle.post_process(outputs)

    def _build_template_mask(self, bbox_xyxy, template_params, device):
        import torch
        from trackit.core.operator.numpy.bbox.utility.image import (
            bbox_clip_to_image_boundary_,
        )
        from trackit.runners.evaluation.distributed.tracker_evaluator.default.pipelines.utils.bbox_mask_gen import (
            get_foreground_bounding_box,
        )

        feat_w, feat_h = self.params.template_feat_size
        stride = (
            float(self.params.template_size[0]) / float(feat_w),
            float(self.params.template_size[1]) / float(feat_h),
        )
        fg = get_foreground_bounding_box(bbox_xyxy.copy(), template_params, stride)
        bbox_clip_to_image_boundary_(fg, np.array((feat_w, feat_h), dtype=np.int64))
        x1, y1, x2, y2 = [int(v) for v in fg]
        x1 = max(0, min(feat_w - 1, x1))
        y1 = max(0, min(feat_h - 1, y1))
        x2 = max(x1 + 1, min(feat_w, x2))
        y2 = max(y1 + 1, min(feat_h, y2))

        mask = torch.zeros((feat_h, feat_w), dtype=torch.long, device=device)
        mask[y1:y2, x1:x2] = 1
        return mask.unsqueeze(0)


def get_tracker_class():
    return LoRATTracker
