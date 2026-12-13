"""LoRAT pixel-aligned crop/resize/normalize directly from CUDA HWC uint8.

Geometry intentionally follows the pinned upstream CPU rasterization rules.
Image sampling, padding, layout and normalization are one Triton launch. This
is an opt-in numerical backend: arithmetic is FP32, not an exactness promise.
"""

import numpy as np
import torch


def crop_geometry(image_size, output_size, params):
    from trackit.core.operator.numpy.bbox.scale_and_translate import (
        bbox_scale_and_translate,
    )
    from trackit.core.operator.numpy.bbox.rasterize import bbox_rasterize_
    from trackit.core.operator.numpy.bbox.utility.image import (
        bbox_clip_to_image_boundary_,
    )

    scale, translation = params
    dtype = scale.dtype if scale.dtype in (np.float32, np.float64) else np.float32
    output_box = bbox_scale_and_translate(
        np.array((0, 0, *image_size), dtype=dtype), scale, translation
    )
    bbox_clip_to_image_boundary_(output_box, np.asarray(output_size))
    bbox_rasterize_(output_box)
    input_box = bbox_scale_and_translate(output_box, 1.0 / scale, -translation / scale)
    bbox_rasterize_(input_box)
    bbox_clip_to_image_boundary_(input_box, np.asarray(image_size, dtype=dtype))
    ib = input_box.astype(np.int64)
    ob = output_box.astype(np.int64)
    # Upstream explicitly converts rasterized boxes to FP32 for this adjustment.
    i, o = ib.astype(np.float32), ob.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        actual_scale = (o[2:] - o[:2]) / (i[2:] - i[:2])
        adjusted = np.stack((actual_scale, o[:2] - i[:2] * actual_scale))
    return ib, ob, adjusted


_SAMPLE = None


def fused_search(image, output_size, params, background):
    """Return fresh BCHW FP32 output and upstream-compatible adjusted params."""
    global _SAMPLE
    if (
        image.device.type != "cuda"
        or image.dtype != torch.uint8
        or not image.is_contiguous()
    ):
        raise ValueError("Fused search requires contiguous CUDA HWC uint8")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected RGB HWC image")
    if (
        background.device != image.device
        or background.dtype != torch.float32
        or background.numel() != 3
        or not background.is_contiguous()
    ):
        raise ValueError("Background must be three FP32 values on the image device")
    width, height = map(int, output_size)
    if min(width, height) < 1:
        raise ValueError("Output dimensions must be positive")
    ib, ob, adjusted = crop_geometry(
        (image.shape[1], image.shape[0]), (width, height), params
    )
    ix, iy, x2, y2 = map(int, ib)
    ox, oy, ox2, oy2 = map(int, ob)
    iw, ih, ow, oh = x2 - ix, y2 - iy, ox2 - ox, oy2 - oy
    valid = min(iw, ih, ow, oh) > 0
    # PyTorch computes scale in double, then casts to float for CUDA FP32 input.
    sx = float(np.float32(iw / ow)) if valid else 0.0
    sy = float(np.float32(ih / oh)) if valid else 0.0
    output = torch.empty(
        (1, 3, height, width), dtype=torch.float32, device=image.device
    )
    if _SAMPLE is None:
        from ._preprocess_kernel import sample

        _SAMPLE = sample
    _SAMPLE[((3 * width * height + 255) // 256,)](
        image,
        background,
        output,
        image.shape[1],
        width,
        height,
        ix,
        iy,
        iw,
        ih,
        ox,
        oy,
        ow,
        oh,
        sx,
        sy,
        valid,
        256,
        enable_fp_fusion=True,
    )
    return output, adjusted
