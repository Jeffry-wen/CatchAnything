"""Bounded image prefetch, atomic outputs and latency summaries."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Dict, List, Mapping
import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serializable: {type(value)!r}")


def _atomic_json(path: Path, value: Mapping[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            default=_json_default,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _latency_distribution(values) -> Dict[str, object]:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"count": 0}
    return {
        "count": int(len(array)),
        "total_seconds": float(array.sum()),
        "mean_ms": float(array.mean() * 1000.0),
        "std_ms": float(array.std() * 1000.0),
        "min_ms": float(array.min() * 1000.0),
        "p50_ms": float(np.quantile(array, 0.50) * 1000.0),
        "p90_ms": float(np.quantile(array, 0.90) * 1000.0),
        "p95_ms": float(np.quantile(array, 0.95) * 1000.0),
        "p99_ms": float(np.quantile(array, 0.99) * 1000.0),
        "max_ms": float(array.max() * 1000.0),
    }


def _read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _read_rgb_timed(path: Path):
    started = time.perf_counter()
    return _read_rgb(path), time.perf_counter() - started


def _prefetch_rgb(paths):
    """Yield one frame in order while decoding exactly one future frame."""

    paths = iter(paths)
    try:
        first = next(paths)
    except StopIteration:
        return
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="image-decode") as pool:
        future = pool.submit(_read_rgb_timed, first)
        current = first
        for following in paths:
            wait_started = time.perf_counter()
            rgb, decode_seconds = future.result()
            wait_seconds = time.perf_counter() - wait_started
            future = pool.submit(_read_rgb_timed, following)
            yield current, rgb, decode_seconds, wait_seconds
            current = following
        wait_started = time.perf_counter()
        rgb, decode_seconds = future.result()
        yield current, rgb, decode_seconds, time.perf_counter() - wait_started


def _image_paths(frames_dir: Path) -> List[Path]:
    paths = sorted(
        path
        for path in frames_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise RuntimeError(f"no images found in {frames_dir}")
    return paths
