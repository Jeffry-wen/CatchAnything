from concurrent.futures import ThreadPoolExecutor
from collections import deque
from pathlib import Path
import time
import numpy as np
from PIL import Image


def _read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _read_rgb_timed(path: Path):
    started = time.perf_counter()
    return _read_rgb(path), time.perf_counter() - started


def _prefetch_rgb(paths, workers=1, decoder=None):
    """Decode in parallel with bounded buffering; yield original frame order.

    One worker keeps the historical one-future behavior. Multiple workers
    queue at most twice their count, without changing RGB decoding semantics.
    """
    if workers not in (1, 2, 4, 8):
        raise ValueError("image decode workers must be 1, 2, 4 or 8")
    paths = iter(paths)
    depth = 1 if workers == 1 else 2 * workers
    from inference.cpu_scheduling import background_thread_initializer

    with ThreadPoolExecutor(
        max_workers=workers,
        thread_name_prefix="image-decode",
        initializer=background_thread_initializer,
    ) as pool:
        pending = deque()

        def decode(path):
            started = time.perf_counter()
            return decoder(path), time.perf_counter() - started

        def submit_next():
            path = next(paths, None)
            if path is not None:
                pending.append(
                    (
                        path,
                        pool.submit(
                            _read_rgb_timed if decoder is None else decode, path
                        ),
                    )
                )

        for _ in range(depth):
            submit_next()
        while pending:
            current, future = pending.popleft()
            wait_started = time.perf_counter()
            rgb, decode_seconds = future.result()
            wait_seconds = time.perf_counter() - wait_started
            submit_next()
            yield current, rgb, decode_seconds, wait_seconds
