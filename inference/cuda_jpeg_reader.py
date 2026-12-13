"""Online CUDA JPEG decoding with bounded asynchronous prefetch.

Two queued batches; independently owned GPU pixels, lazy CPU copies for slow
requests. Replay may retain at most its configured history on the GPU.
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from inference.cpu_scheduling import background_thread_initializer
import time
import threading

statistics = dict(
    decoded_frames=0,
    cpu_downloads=0,
    pillow_frames=0,
    jpeg_cpu_fallback_frames=0,
    jpeg_header_and_fallback_seconds=0.0,
    png_frames=0,
    png_decode_seconds=0.0,
    png_upload_submit_seconds=0.0,
    reader_wait_seconds=0.0,
    cpu_download_seconds=0.0,
)


class CudaRGB:
    def __init__(self, pixels, ready):
        self.pixels, self.ready = pixels, ready
        self.shape = tuple(pixels.shape)
        self._cpu = None
        self._cpu_lock = threading.Lock()

    def __array__(self, dtype=None, copy=None):
        import torch

        if self._cpu is None:
            # Fast-thread audit and slow-thread preprocessing may touch the
            # same owned frame. Publish only one complete, read-only snapshot.
            with self._cpu_lock:
                if self._cpu is None:
                    started = time.perf_counter()
                    with torch.cuda.device(self.pixels.device):
                        stream = torch.cuda.current_stream(self.pixels.device)
                        stream.wait_event(self.ready)
                        self.pixels.record_stream(stream)
                        pixels = self.pixels.cpu().numpy()
                    pixels.flags.writeable = False
                    self._cpu = pixels
                    statistics["cpu_downloads"] += 1
                    statistics["cpu_download_seconds"] += time.perf_counter() - started
        value = self._cpu if dtype is None else self._cpu.astype(dtype, copy=False)
        return value.copy() if copy else value

    def copy(self):
        import numpy as np

        return np.asarray(self).copy()


def prefetch(paths, batch_size=4, optimized=False, pipeline=False, png_workers=8):
    """Preserve order; batch only JPEG, stream CPU formats with two workers.

    Grouping consumes paths lazily. Each homogeneous run owns its bounded
    prefetcher, so mixed-format inputs cannot reorder or lose boundary frames.
    PNG uses the original Pillow RGB semantics, two workers and four queued
    frames; a ready PNG is delivered without waiting for a four-frame batch.
    """
    from inference.core.slow_fast_sys.image_prefetch import _prefetch_rgb

    if batch_size not in (1, 4):
        raise ValueError("JPEG batch must be 1 or 4")
    for is_jpeg, group in groupby(
        paths, key=lambda p: p.suffix.lower() in (".jpg", ".jpeg")
    ):
        reader = (
            _prefetch_jpeg(group, batch_size)
            if is_jpeg
            else _prefetch_png_uploaded(group, pipeline=pipeline, workers=png_workers)
            if optimized
            else _prefetch_rgb(group, workers=2)
        )
        try:
            for item in reader:
                if not is_jpeg:
                    statistics["pillow_frames"] += 1
                yield item
        finally:
            reader.close()


def native_png_rgb(path):
    """libpng RGB for ordinary PNG; preserve Pillow behavior for other formats.

    IMREAD_UNCHANGED ignores EXIF orientation and retains alpha/bit depth, so
    dropping alpha matches Pillow.convert('RGB'); 16-bit sources use Pillow.
    """
    import cv2
    import numpy as np
    from inference.core.slow_fast_sys.image_prefetch import _read_rgb

    if path.suffix.lower() != ".png":
        return _read_rgb(path)
    pixels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if pixels is None or pixels.dtype != np.uint8:
        return _read_rgb(path)
    if pixels.ndim == 2:
        return cv2.cvtColor(pixels, cv2.COLOR_GRAY2RGB)
    if pixels.shape[2] not in (3, 4):
        return _read_rgb(path)
    return cv2.cvtColor(
        pixels, cv2.COLOR_BGRA2RGB if pixels.shape[2] == 4 else cv2.COLOR_BGR2RGB
    )


def _prefetch_png_uploaded(paths, pipeline=False, workers=8):
    """Four CPU decoders, two queued uploads, owned device pixels for replay.

    Only the producer waits before reusing pinned staging. GPU frames are never
    reused, and their original read-only RGB remains available to the slow model.
    """
    import torch
    import numpy as np
    from inference.core.slow_fast_sys.image_prefetch import _prefetch_rgb

    device = torch.device("cuda:0")
    stream = torch.cuda.Stream(device=device)
    if pipeline:
        import cv2

        cv2.setNumThreads(1)
    decoded = (
        _prefetch_rgb(paths, workers=workers, decoder=native_png_rgb)
        if pipeline
        else _prefetch_rgb(paths, workers=4)
    )
    staging = [None, None, None]
    cursor = 0

    def upload_next():
        nonlocal cursor
        item = next(decoded, None)
        if item is None:
            return None
        path, rgb, seconds, _ = item
        upload_started = time.perf_counter()
        slot = cursor % len(staging)
        cursor += 1
        with torch.cuda.device(device), torch.cuda.stream(stream):
            previous = staging[slot]
            if previous is not None:
                previous[1].synchronize()
            host = (
                previous[0]
                if previous is not None and tuple(previous[0].shape) == rgb.shape
                else torch.empty(rgb.shape, dtype=torch.uint8, pin_memory=True)
            )
            np.copyto(host.numpy(), rgb)
            pixels = torch.empty(rgb.shape, dtype=torch.uint8, device=device)
            pixels.copy_(host, non_blocking=True)
            ready = torch.cuda.Event()
            ready.record(stream)
            staging[slot] = (host, ready)
        rgb.flags.writeable = False
        frame = CudaRGB(pixels, ready)
        frame._cpu = rgb
        statistics["png_frames"] += 1
        statistics["png_decode_seconds"] += seconds
        statistics["png_upload_submit_seconds"] += time.perf_counter() - upload_started
        return path, frame, seconds

    try:
        with ThreadPoolExecutor(
            max_workers=1,
            initializer=background_thread_initializer,
            thread_name_prefix="png-upload",
        ) as pool:
            pending = deque(pool.submit(upload_next) for _ in range(2))
            try:
                while pending:
                    started = time.perf_counter()
                    item = pending.popleft().result()
                    wait = time.perf_counter() - started
                    statistics["reader_wait_seconds"] += wait
                    if item is None:
                        break
                    pending.append(pool.submit(upload_next))
                    yield (*item, wait)
            finally:
                for future in pending:
                    future.cancel()
    finally:
        decoded.close()
        # Keep pinned source storage alive until all outstanding DMA completes.
        for item in staging:
            if item is not None:
                item[1].synchronize()


def jpeg_cpu_fallback(encoded):
    """Inspect each encoded frame: CUDA is used only for three-channel JPEG.

    The deployed nvJPEG path corrupts some grayscale JPEGs, including when
    requesting GRAY output. Decode L/CMYK and disguised non-JPEG files with
    Pillow and retain its raw orientation/convert('RGB') semantics. Never cache
    this decision by sequence: frame modes can change within a video.
    """
    import io
    import numpy as np
    from PIL import Image

    with Image.open(io.BytesIO(encoded.numpy().tobytes())) as image:
        if image.format == "JPEG" and image.mode == "RGB":
            return None
        return np.array(image.convert("RGB"), copy=True)


def _prefetch_jpeg(paths, batch_size):
    import torch
    from torchvision.io import decode_jpeg, read_file

    if batch_size not in (1, 4):
        raise ValueError("JPEG batch must be 1 or 4")
    device = torch.device("cuda:0")
    stream = torch.cuda.Stream(device=device)
    paths = iter(paths)

    def decode(selected):
        started = time.perf_counter()
        encoded = [read_file(str(p)) for p in selected]
        checked = time.perf_counter()
        cpu = [jpeg_cpu_fallback(data) for data in encoded]
        fallback_indices = [i for i, value in enumerate(cpu) if value is not None]
        cuda_indices = [i for i, value in enumerate(cpu) if value is None]
        statistics["jpeg_cpu_fallback_frames"] += len(fallback_indices)
        statistics["jpeg_header_and_fallback_seconds"] += time.perf_counter() - checked
        pixels = [None] * len(selected)
        with torch.cuda.device(device), torch.cuda.stream(stream):
            if cuda_indices:
                values = decode_jpeg(
                    [encoded[i] for i in cuda_indices], mode="RGB", device=device
                )
                for i, value in zip(cuda_indices, values):
                    pixels[i] = value.permute(1, 2, 0).contiguous()
            for i in fallback_indices:
                pixels[i] = torch.from_numpy(cpu[i]).to(device=device)
            ready = torch.cuda.Event()
            ready.record(stream)
        statistics["decoded_frames"] += len(selected)
        seconds = (time.perf_counter() - started) / len(selected)
        result = []
        for i, (path, value) in enumerate(zip(selected, pixels)):
            frame = CudaRGB(value, ready)
            if cpu[i] is not None:
                cpu[i].flags.writeable = False
                frame._cpu = cpu[i]
            result.append((path, frame, seconds))
        return result

    with ThreadPoolExecutor(
        max_workers=1,
        initializer=background_thread_initializer,
        thread_name_prefix="nvjpeg",
    ) as pool:
        pending = deque()

        def submit():
            selected = []
            for _ in range(batch_size):
                path = next(paths, None)
                if path is None:
                    break
                selected.append(path)
            if selected:
                pending.append(pool.submit(decode, selected))

        try:
            submit()
            submit()
            while pending:
                started = time.perf_counter()
                values = pending.popleft().result()
                wait = time.perf_counter() - started
                submit()
                for index, (path, rgb, seconds) in enumerate(values):
                    yield path, rgb, seconds, wait if index == 0 else 0.0
        finally:
            for future in pending:
                future.cancel()
