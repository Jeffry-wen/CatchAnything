"""Ordered, bounded, full-resolution RGB decoding with per-thread JPEG handles."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from ctypes.util import find_library
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image

_local = threading.local()
_library = None


def prepare(method):
    global _library
    if method not in ("pillow", "turbojpeg"):
        raise ValueError(method)
    if method == "turbojpeg":
        from turbojpeg import TurboJPEG, TJPF_RGB

        _library = find_library("turbojpeg")
        if not _library:
            raise RuntimeError(
                "libturbojpeg is required; do not silently switch decoders"
            )
        TurboJPEG(_library)
    return dict(
        method=method,
        library=_library,
        pixel_format="RGB",
        exif_orientation="ignored_like_original_pillow",
        workers=2,
        queue_depth=4,
    )


def decode(path, method):
    start = time.perf_counter()
    path = Path(path)
    read_seconds = None
    fallback = False
    if method == "turbojpeg":
        from turbojpeg import TurboJPEG, TJPF_RGB

        data = path.read_bytes()
        read_seconds = time.perf_counter() - start
        if data.startswith(b"\xff\xd8"):
            if not hasattr(_local, "jpeg"):
                _local.jpeg = TurboJPEG(_library)
            pixels = _local.jpeg.decode(data, pixel_format=TJPF_RGB)
        else:
            # Non-JPEG formats retain the original decoder and are counted.
            from io import BytesIO

            fallback = True
            with Image.open(BytesIO(data)) as image:
                pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    elif method == "pillow":
        with Image.open(path) as image:
            pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    else:
        raise ValueError(method)
    if (
        pixels is None
        or pixels.ndim != 3
        or pixels.shape[2] != 3
        or pixels.dtype != np.uint8
    ):
        raise ValueError(f"Invalid RGB decode: {path}")
    pixels = np.ascontiguousarray(pixels)
    duration = time.perf_counter() - start
    return pixels, dict(
        total_seconds=duration,
        file_read_seconds=read_seconds,
        decode_export_seconds=duration - read_seconds
        if read_seconds is not None
        else None,
        non_jpeg_fallback=fallback,
    )


def prefetch(paths, *, method, workers=2, records=None, profiler=None):
    if workers != 2:
        raise ValueError("The decoder preserves two workers and a four-frame queue")
    paths = iter(paths)
    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="image-decode"
    ) as pool:
        pending = deque()

        def submit():
            path = next(paths, None)
            if path is not None:
                pending.append((path, pool.submit(decode, path, method)))

        for _ in range(2 * workers):
            submit()
        while pending:
            path, future = pending.popleft()
            start = time.perf_counter()
            rgb, detail = future.result()
            wait = time.perf_counter() - start
            submit()
            if records is not None:
                records.append(
                    dict(
                        detail,
                        wait_seconds=wait,
                        path=str(path),
                        phase=profiler.phase if profiler else "unprofiled",
                    )
                )
            yield path, rgb, detail["total_seconds"], wait


class TimedIterator:
    def __init__(self, iterator, profiler):
        self.iterator, self.profiler = iterator, profiler

    def __iter__(self):
        return self

    def __next__(self):
        with self.profiler.span("input_next"):
            return next(self.iterator)

    def close(self):
        self.iterator.close()
