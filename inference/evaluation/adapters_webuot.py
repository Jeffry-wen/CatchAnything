"""WebUOT-1M test480, static language input and annotation-free decoded frames.

The distributed ``00000001.jpg`` is a bounding-box visualization, not an input
frame. Only the full, explicitly prepared MP4 sequence in ``imgs`` is accepted.
The completion manifest is written by ``inference.evaluation.prepare_webuot``; partial caches
or caches decoded from a nonzero video offset are deliberately rejected.

GT and absent flags are catalog/scorer metadata only. Official WebUOT scoring
does not mask absent frames; consumers must not infer a scoring policy from the
presence of the diagnostic ``absent`` field.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import struct

import numpy as np

from inference.common import sha256
from .data import read_boxes


SPLIT = Path(__file__).resolve().parent / "splits/webuot_test.txt"
EXPECTED_SEQUENCE_COUNT = 480
FRAME_MANIFEST = ".frames_complete.json"


def _sequence_names() -> list[str]:
    names = SPLIT.read_text(encoding="utf-8").splitlines()
    expected = [
        f"WebUOT-1M_Test_{i:06d}" for i in range(1, EXPECTED_SEQUENCE_COUNT + 1)
    ]
    if names != expected:
        raise ValueError("Invalid pinned WebUOT-1M test480 sequence list")
    return names


def _require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required WebUOT-1M file: {path}")
    return path


def _test_root(root: Path, names: list[str]) -> Path:
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Missing WebUOT-1M dataset root: {root}")
    nested = root / "Test"
    if nested.is_dir():
        if any((root / name).is_dir() for name in names):
            raise ValueError(
                f"Ambiguous WebUOT-1M root has both flat and Test sequences: {root}"
            )
        root = nested
    actual = {
        p.name
        for p in root.iterdir()
        if p.is_dir() and p.name.startswith("WebUOT-1M_Test_")
    }
    missing, extra = set(names) - actual, actual - set(names)
    if missing:
        raise FileNotFoundError(
            f"Incomplete WebUOT-1M test480; missing {len(missing)} sequences: {sorted(missing)[:3]}"
        )
    if extra:
        raise ValueError(
            f"Unexpected WebUOT-1M test sequence identities: {sorted(extra)[:3]}"
        )
    return root


def _png_dimensions(path: Path) -> tuple[int, int]:
    with path.open("rb") as stream:
        header = stream.read(24)
    if (
        len(header) != 24
        or header[:8] != b"\x89PNG\r\n\x1a\n"
        or header[12:16] != b"IHDR"
    ):
        raise ValueError(f"Invalid decoded PNG header: {path}")
    return struct.unpack(">II", header[16:24])


def _image_dimensions(path: Path, image_format: str) -> tuple[int, int]:
    if image_format == "png":
        return _png_dimensions(path)
    from PIL import Image

    try:
        with Image.open(path) as image:
            if image.format != "JPEG":
                raise ValueError(f"Invalid decoded JPEG format: {path}")
            return image.size
    except (OSError, SyntaxError) as error:
        raise ValueError(f"Invalid decoded JPEG header: {path}") from error


def _decoded_images(
    sequence: Path, count: int, gt: Path, absent: Path
) -> tuple[list[str], dict]:
    manifest_path = _require_file(sequence / FRAME_MANIFEST)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError) as error:
        raise ValueError(
            f"Invalid WebUOT-1M frame completion manifest: {manifest_path}"
        ) from error
    if not isinstance(manifest, dict):
        raise ValueError(
            f"Expected an object in WebUOT-1M frame manifest: {manifest_path}"
        )
    expected = {
        "schema_version": 1,
        "frame_count": count,
        "gt_frame_count": count,
        "frame_origin": 0,
        "frame_index_start": 1,
        "frames_directory": "imgs",
        "preview_excluded": True,
    }
    for key, value in expected.items():
        if manifest.get(key) != value or type(manifest.get(key)) is not type(value):
            raise ValueError(f"Invalid WebUOT-1M frame manifest {key}: {sequence.name}")
    image_format = manifest.get("image_format")
    if image_format not in ("png", "jpg"):
        raise ValueError(
            f"Invalid WebUOT-1M frame manifest image_format: {sequence.name}"
        )
    expected_decoder = "opencv" if image_format == "jpg" else "ffmpeg"
    if manifest.get("decoder") != expected_decoder:
        raise ValueError(f"Invalid WebUOT-1M frame manifest decoder: {sequence.name}")
    if image_format == "jpg" and (
        type(manifest.get("jpeg_quality")) is not int or manifest["jpeg_quality"] != 100
    ):
        raise ValueError(
            f"WebUOT-1M JPEG preparation must use official quality 100: {sequence.name}"
        )
    video = _require_file(sequence / f"{sequence.name}.mp4")
    stat = video.stat()
    if (
        manifest.get("video_size_bytes") != stat.st_size
        or manifest.get("video_mtime_ns") != stat.st_mtime_ns
    ):
        raise ValueError(f"WebUOT-1M source video changed after decoding: {video}")
    if not re.fullmatch(r"[0-9a-f]{64}", str(manifest.get("video_sha256", ""))):
        raise ValueError(f"Missing WebUOT-1M source video digest: {sequence.name}")
    for key, source in (("groundtruth_sha256", gt), ("absent_sha256", absent)):
        if manifest.get(key) != sha256(source):
            raise ValueError(
                f"WebUOT-1M annotation changed after decoding ({key}): {sequence.name}"
            )
    images_root = sequence / "imgs"
    if not images_root.is_dir():
        raise FileNotFoundError(
            f"Missing decoded WebUOT-1M frames; prepare the MP4 first: {images_root}"
        )
    expected_names = [f"{i:08d}.{image_format}" for i in range(1, count + 1)]
    actual_names = sorted(p.name for p in images_root.iterdir())
    if actual_names != expected_names:
        raise ValueError(
            f"Noncontiguous or unexpected decoded WebUOT-1M frames: {sequence.name}"
        )
    images = [_require_file(images_root / name) for name in expected_names]
    # Every image is checked by the preparer. Check both endpoints again here,
    # while avoiding a second open of every frame in the entire benchmark.
    dimensions = (manifest.get("width"), manifest.get("height"))
    if any(type(v) is not int or v <= 0 for v in dimensions):
        raise ValueError(f"Invalid WebUOT-1M decoded dimensions: {sequence.name}")
    if (
        _image_dimensions(images[0], image_format) != dimensions
        or _image_dimensions(images[-1], image_format) != dimensions
    ):
        raise ValueError(
            f"Decoded WebUOT-1M dimensions disagree with manifest: {sequence.name}"
        )
    return [str(p.resolve()) for p in images], manifest


def load_webuot(root: Path, split: str = "test") -> list[dict]:
    """Load exactly 480 official test videos; never fall back to preview JPEGs."""
    if split != "test":
        raise ValueError("WebUOT-1M evaluation supports the fixed test480 split only")
    names = _sequence_names()
    root = _test_root(Path(root), names)
    entries = []
    for name in names:
        sequence = root / name
        gt = _require_file(sequence / "groundtruth_rect.txt")
        absent = _require_file(sequence / "absent.txt")
        language_path = _require_file(sequence / "language.txt")
        boxes = read_boxes(gt)
        if len(boxes) < 2 or not np.isfinite(boxes).all() or np.any(boxes[:, 2:] < 0):
            raise ValueError(f"Invalid WebUOT-1M ground truth: {name}")
        raw = absent.read_text(encoding="utf-8-sig").strip()
        try:
            flags = np.asarray([float(v) for v in re.split(r"[,\s]+", raw) if v])
        except ValueError as error:
            raise ValueError(f"Invalid WebUOT-1M absent labels: {name}") from error
        if len(flags) != len(boxes) or not np.isin(flags, [0, 1]).all():
            raise ValueError(f"WebUOT-1M GT/absent length or flag mismatch: {name}")
        if np.any(boxes[flags == 0, 2:] <= 0):
            raise ValueError(f"Invalid visible WebUOT-1M ground truth: {name}")
        lines = language_path.read_text(encoding="utf-8-sig").splitlines()
        if len(lines) != 1 or not lines[0].strip():
            raise ValueError(
                f"Expected the single official WebUOT-1M language description: {name}"
            )
        images, manifest = _decoded_images(sequence, len(boxes), gt, absent)
        entries.append(
            {
                "name": name,
                "images": images,
                "language": lines[0].strip(),
                "language_source": str(language_path),
                "language_protocol": "official-single-static-description",
                "groundtruth": str(gt),
                "absent": str(absent),
                "gt_start": 0,
                "gt_count": len(boxes),
                "split": "test",
                "decoded_frames_manifest": str(sequence / FRAME_MANIFEST),
                "decoded_frames_manifest_sha256": sha256(sequence / FRAME_MANIFEST),
                "source_video_sha256": manifest["video_sha256"],
                "frame_protocol": "mp4-full-sequence-from-frame-zero",
                "frame_preparation": {
                    key: manifest[key]
                    for key in (
                        "decoder",
                        "image_format",
                        "frame_origin",
                        "frame_index_start",
                        "width",
                        "height",
                        "jpeg_quality",
                    )
                    if key in manifest
                },
                "distributed_preview_used": False,
            }
        )
    return entries
