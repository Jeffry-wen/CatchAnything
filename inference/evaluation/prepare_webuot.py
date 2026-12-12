"""Prepare WebUOT-1M videos without ever using the GT-painted preview image.

Example (CPU, official JPEG quality 100):
    python -m inference.evaluation.prepare_webuot --archive datasets/WebUOT-1M/Test.zip \
        --dataset-root datasets/WebUOT-1M/Test --workers 2

OpenCV sequential decoding and JPEG quality 100 match the public Videos2Frames.py.
No FPS conversion, frame sampling, resizing, or annotation drawing is performed.
The root 00000001.jpg is a ground-truth preview and is explicitly excluded.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime as dt
import fcntl
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
import time
import zipfile
import zlib


def _utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _json(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def _sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_archive(archive, dataset_root, audit_path):
    """Validate every central-directory path and CRC; never overwrite differences."""
    archive = archive.resolve(strict=True)
    dataset_root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    seen, normalized = set(), set()
    copied = existing = 0
    with zipfile.ZipFile(archive) as bundle:
        entries = bundle.infolist()
        targets = []
        for entry in entries:
            name = entry.filename
            parts = PurePosixPath(name)
            if (
                not name
                or "\\" in name
                or "\x00" in name
                or parts.is_absolute()
                or ".." in parts.parts
                or parts.parts[0] != "Test"
            ):
                raise ValueError(f"Unsafe ZIP path: {name!r}")
            if name in seen or str(parts) in normalized:
                raise ValueError(f"Duplicate ZIP path: {name!r}")
            seen.add(name)
            normalized.add(str(parts))
            if stat.S_ISLNK(entry.external_attr >> 16) or entry.flag_bits & 1:
                raise ValueError(
                    f"Symlink/encrypted ZIP member is unsupported: {name!r}"
                )
            target = dataset_root.joinpath(*parts.parts[1:])
            for ancestor in [target, *target.parents]:
                if ancestor == dataset_root.parent:
                    break
                if ancestor.is_symlink():
                    raise ValueError(f"Symlink extraction target: {ancestor}")
            targets.append((entry, target))
        for entry, target in targets:
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if not target.is_file() or target.stat().st_size != entry.file_size:
                    raise ValueError(f"Existing data differs from ZIP: {target}")
                crc = 0
                with target.open("rb") as source:
                    for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                        crc = zlib.crc32(chunk, crc)
                if crc != entry.CRC:
                    raise ValueError(f"Existing CRC differs from ZIP: {target}")
                existing += 1
                continue
            fd, temp_name = tempfile.mkstemp(
                prefix=".webuot_extract_", dir=target.parent
            )
            temp = Path(temp_name)
            try:
                with os.fdopen(fd, "wb") as output, bundle.open(entry) as source:
                    for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                        output.write(chunk)  # ZipExtFile checks CRC at EOF.
                if temp.stat().st_size != entry.file_size:
                    raise ValueError(f"Incorrect extracted size: {target}")
                os.chmod(temp, 0o664)
                os.link(temp, target)  # exclusive create, never overwrite
                copied += 1
            finally:
                temp.unlink(missing_ok=True)
    record = {
        "status": "passed",
        "archive": str(archive),
        "dataset_root": str(dataset_root),
        "archive_sha256": _sha256(archive),
        "entries": len(entries),
        "crc_verified_files": copied + existing,
        "new_files": copied,
        "matching_existing_files": existing,
        "path_safety": "passed",
        "symlink_members": 0,
        "duplicate_members": 0,
        "bytes_uncompressed": sum(entry.file_size for entry in entries),
        "finished_at_utc": _utc(),
        "elapsed_seconds": time.monotonic() - started,
    }
    _json(audit_path, record)
    return record


def inspect_sequence(sequence):
    required = [
        "groundtruth_rect.txt",
        "absent.txt",
        "language.txt",
        "attributes.txt",
        sequence.name + ".mp4",
    ]
    for name in required:
        if not (sequence / name).is_file() or (sequence / name).is_symlink():
            raise ValueError(f"Missing or unsafe source file: {sequence / name}")
    rows = [
        [float(value) for value in re.split(r"[,\s]+", line.strip())]
        for line in (sequence / "groundtruth_rect.txt")
        .read_text(encoding="utf-8-sig")
        .splitlines()
        if line.strip()
    ]
    absent = [int(value) for value in (sequence / "absent.txt").read_text().split()]
    if not rows or len(rows) != len(absent) or set(absent) - {0, 1}:
        raise ValueError(f"{sequence.name}: invalid GT/absence lengths or flags")
    for index, box in enumerate(rows):
        if len(box) != 4 or not all(math.isfinite(value) for value in box):
            raise ValueError(f"{sequence.name}: malformed GT at frame {index + 1}")
        if (box[2] <= 0 or box[3] <= 0) and absent[index] == 0:
            raise ValueError(
                f"{sequence.name}: invalid visible GT at frame {index + 1}"
            )
    language = (sequence / "language.txt").read_text(encoding="utf-8-sig").strip()
    if not language:
        raise ValueError(f"{sequence.name}: empty natural language")
    return {
        "name": sequence.name,
        "gt_frame_count": len(rows),
        "absent_frames": sum(absent),
        "language": language,
    }


def _validate_frames(directory, count, dimensions):
    from PIL import Image

    files = sorted(directory.iterdir())
    if [file.name for file in files] != [f"{i:08d}.jpg" for i in range(1, count + 1)]:
        raise ValueError(f"{directory}: frame numbering/count differs from GT")
    total = 0
    # Open every JPEG header; fully decode three independent samples.
    samples = {1, max(1, count // 2), count}
    for index, file in enumerate(files, start=1):
        if file.is_symlink() or not file.is_file():
            raise ValueError(f"Unsafe image path: {file}")
        with Image.open(file) as image:
            if (
                image.format != "JPEG"
                or image.size != dimensions
                or image.mode != "RGB"
            ):
                raise ValueError(f"Invalid JPEG dimensions/mode: {file}")
            if index in samples:
                image.load()
        total += file.stat().st_size
    return total


def prepare_sequence(sequence_string):
    import cv2

    cv2.setNumThreads(1)
    sequence = Path(sequence_string)
    info = inspect_sequence(sequence)
    video = sequence / (sequence.name + ".mp4")
    count = info["gt_frame_count"]
    # Explicit decoder threads avoid disturbing concurrently running evaluations.
    if not hasattr(cv2, "CAP_PROP_N_THREADS"):
        raise RuntimeError("OpenCV >= 4.5 with CAP_PROP_N_THREADS is required")
    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {video}")
    dimensions = (
        int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    advertised_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if advertised_count != count:
        capture.release()
        raise ValueError(
            f"{sequence.name}: video header {advertised_count} != GT {count}"
        )
    identity = {
        "schema_version": 1,
        "decoder": "opencv",
        "image_format": "jpg",
        "jpeg_quality": 100,
        "frame_origin": 0,
        "frame_index_start": 1,
        "frames_directory": "imgs",
        "preview_excluded": True,
        "frame_count": count,
        "gt_frame_count": count,
        "width": dimensions[0],
        "height": dimensions[1],
        "video_sha256": _sha256(video),
        "video_size_bytes": video.stat().st_size,
        "video_mtime_ns": video.stat().st_mtime_ns,
        "groundtruth_sha256": _sha256(sequence / "groundtruth_rect.txt"),
        "absent_sha256": _sha256(sequence / "absent.txt"),
    }
    output = sequence / "imgs"
    marker = sequence / ".frames_complete.json"
    prepared = sequence / ".frames_complete.prepared.json"
    temp = sequence / ".imgs_preparing_jpeg100"
    ownership = sequence / ".imgs_preparing_jpeg100.json"
    if output.exists():
        capture.release()
        # Recover the atomic directory/marker publication interruption window.
        record_path = marker if marker.is_file() else prepared
        if not record_path.is_file():
            raise ValueError(
                f"{sequence.name}: existing imgs has no matching completion marker"
            )
        record = json.loads(record_path.read_text())
        if any(record.get(key) != value for key, value in identity.items()):
            raise ValueError(
                f"{sequence.name}: existing frames differ from source/config"
            )
        total = _validate_frames(output, count, dimensions)
        if total != record["frames_bytes"]:
            raise ValueError(
                f"{sequence.name}: existing image sizes differ from completion record"
            )
        if not marker.exists():
            prepared.replace(marker)
        ownership.unlink(missing_ok=True)
        return {**record, "resumed": True}
    if marker.exists():
        capture.release()
        raise ValueError(f"{sequence.name}: completion marker exists without imgs")
    if temp.exists():
        if (
            not ownership.is_file()
            or json.loads(ownership.read_text()).get("identity") != identity
        ):
            capture.release()
            raise ValueError(
                f"{sequence.name}: refusing unrelated partial frame directory"
            )
        shutil.rmtree(temp)  # only our identified, incomplete sequence output
    temp.mkdir()
    _json(
        ownership, {"identity": identity, "started_at_utc": _utc(), "pid": os.getpid()}
    )
    started = time.monotonic()
    decoded = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            decoded += 1
            if decoded > count or (frame.shape[1], frame.shape[0]) != dimensions:
                raise ValueError(
                    f"{sequence.name}: unexpected video count/dimensions at frame {decoded}"
                )
            # This is the public dataset's conversion recipe. The root preview
            # is never read, copied, or drawn into these images.
            if not cv2.imwrite(
                str(temp / f"{decoded:08d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 100]
            ):
                raise RuntimeError(f"{sequence.name}: JPEG write failed at {decoded}")
    finally:
        capture.release()
    if decoded != count:
        raise ValueError(
            f"{sequence.name}: decoded {decoded} frames but GT has {count}"
        )
    total = _validate_frames(temp, count, dimensions)
    record = {
        **identity,
        "name": sequence.name,
        "opencv_version": cv2.__version__,
        "opencv_threads": 1,
        "decoder_threads": 1,
        "source_video_fps": fps,
        "decoded_frame_count": decoded,
        "frames_bytes": total,
        "sampled_image_decode_indices": sorted({1, max(1, count // 2), count}),
        "first_image_sha256": _sha256(temp / "00000001.jpg"),
        "last_image_sha256": _sha256(temp / f"{count:08d}.jpg"),
        "absent_frames": info["absent_frames"],
        "elapsed_seconds": time.monotonic() - started,
        "completed_at_utc": _utc(),
        "resumed": False,
    }
    _json(prepared, record)
    temp.rename(output)
    prepared.replace(marker)
    ownership.unlink()
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        help="Optional Test.zip: safe extraction/CRC verification before decoding",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Test directory containing WebUOT-1M_Test_NNNNNN folders",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--audit-output",
        type=Path,
        help="Default: dataset-root.parent/frame_decode_audit.json",
    )
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 2:
        parser.error("workers must be 1 or 2 to bound background CPU/IO contention")
    root = args.dataset_root.expanduser().resolve()
    root.parent.mkdir(parents=True, exist_ok=True)
    audit_path = (
        args.audit_output.expanduser().resolve()
        if args.audit_output
        else root.parent / "frame_decode_audit.json"
    )
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    lock = (root.parent / ".webuot_prepare.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.archive:
        extract_archive(args.archive, root, root.parent / "extraction_audit.json")
    if args.extract_only:
        if not args.archive:
            parser.error("--extract-only requires --archive")
        return
    if not root.is_dir():
        parser.error("dataset-root is missing; provide --archive for first extraction")
    sequences = sorted(
        path
        for path in root.iterdir()
        if path.is_dir() and re.fullmatch(r"WebUOT-1M_Test_\d{6}", path.name)
    )
    if not sequences:
        raise ValueError("No WebUOT test sequences found")
    annotations = [inspect_sequence(sequence) for sequence in sequences]
    started = time.monotonic()
    started_at = _utc()
    results, errors = [], []

    def save():
        record = {
            "schema_version": 1,
            "status": "running",
            "dataset_root": str(root),
            "started_at_utc": started_at,
            "updated_at_utc": _utc(),
            "sequences_expected": len(sequences),
            "sequences_completed": len(results),
            "frames_expected": sum(row["gt_frame_count"] for row in annotations),
            "frames_completed": sum(row["frame_count"] for row in results),
            "frames_bytes": sum(row["frames_bytes"] for row in results),
            "absent_frames": sum(row["absent_frames"] for row in annotations),
            "elapsed_seconds": time.monotonic() - started,
            "preview_excluded": True,
            "decoder": "opencv",
            "image_format": "jpg",
            "jpeg_quality": 100,
            "workers": args.workers,
            "decoder_threads_per_worker": 1,
            "no_frame_resampling": True,
            "errors": errors,
            "sequences": results,
        }
        if len(results) + len(errors) == len(sequences):
            record["status"] = "passed" if not errors else "failed"
        _json(audit_path, record)
        return record

    save()
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as executor:
        futures = {
            executor.submit(prepare_sequence, str(sequence)): sequence.name
            for sequence in sequences
        }
        for future in as_completed(futures):
            name = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                errors.append({"name": name, "error": repr(exc)})
                print(f"FAILED {name}: {exc}", flush=True)
            record = save()
            print(
                f"Completed {len(results)}/{len(sequences)} sequences; "
                f"frames {record['frames_completed']}/{record['frames_expected']}; "
                f"JPEG {record['frames_bytes'] / 1e9:.2f} GB; "
                f"elapsed {record['elapsed_seconds']:.1f}s; errors {len(errors)}",
                flush=True,
            )
    if save()["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
