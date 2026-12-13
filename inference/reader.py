"""Ordered bounded RGB input; decoder selection does not alter tracking policy."""

from inference.core.slow_fast_sys.image_prefetch import (
    _prefetch_rgb as _pillow_prefetch,
)
from inference.core.slow_fast_sys.io_utils import (
    _read_rgb as read_rgb,
    _image_paths as image_paths,
)

_method = "pillow"
_jpeg_batch = 4
_optimized = False
_pipeline = False
_png_workers = 8


def configure_reader(
    method, jpeg_batch=4, optimized=False, pipeline=False, png_workers=8
):
    global _method, _jpeg_batch, _optimized, _pipeline, _png_workers
    if png_workers not in (1, 2, 4, 8):
        raise ValueError(png_workers)
    _png_workers = png_workers
    _pipeline = pipeline
    _optimized = optimized
    if jpeg_batch not in (1, 4):
        raise ValueError(jpeg_batch)
    _jpeg_batch = jpeg_batch
    if method not in ("pillow", "turbojpeg", "cuda"):
        raise ValueError(method)
    if method == "turbojpeg":
        from .turbojpeg_reader import prepare

        prepare(method)
    _method = method


def prefetch_rgb(paths, workers=2):
    if _method == "cuda":
        from .cuda_jpeg_reader import prefetch

        return prefetch(
            paths,
            batch_size=_jpeg_batch,
            optimized=_optimized,
            pipeline=_pipeline,
            png_workers=_png_workers,
        )
    if _method == "pillow":
        return _pillow_prefetch(paths, workers=workers)
    from .turbojpeg_reader import prefetch

    return prefetch(paths, method="turbojpeg", workers=workers)
