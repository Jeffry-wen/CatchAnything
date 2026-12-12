"""MGIT tiny NL-only OPE adapter; default is the FIRST action, held fixed.

Public MGIT test annotations contain only restart boxes. They are deliberately
not exposed as evaluation ground truth. Test predictions must be submitted to
the benchmark server; the validation split can be scored locally.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path


SPLIT_DIR = Path(__file__).resolve().parent / "splits"
SOURCE_COMMIT = "d264d8de33a8f7541a251042714065a9f82ada6b"


def _one_existing(candidates: list[Path], description: str) -> Path:
    matches = [p for p in candidates if p.exists()]
    if not matches:
        paths = "\n  ".join(str(p) for p in candidates)
        raise FileNotFoundError(
            f"Missing MGIT {description}. Expected one of:\n  {paths}"
        )
    # A duplicated dataset layout is ambiguous even when one copy looks usable.
    unique = {p.resolve() for p in matches}
    if len(unique) > 1:
        raise ValueError(f"Ambiguous MGIT {description}: {matches}")
    return matches[0]


def _images(root: Path, split: str, name: str) -> list[str]:
    nested = root / "data" / split / name / f"frame_{name}"
    flat = root / "data" / split / name
    # The official layout is nested. A flattened copy is supported, as used by
    # some published trackers, without recursively mixing different frame sets.
    candidates = [
        p
        for p in (nested, flat)
        if p.is_dir()
        and any(
            q.is_file() and q.suffix.lower() in {".jpg", ".jpeg", ".png"}
            for q in p.iterdir()
        )
    ]
    directory = _one_existing(candidates or [nested], f"{name} frame directory")
    frames = [
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    if not frames or any(not p.stem.isdecimal() for p in frames):
        raise ValueError(
            f"MGIT {name}: expected nonempty numeric frame filenames in {directory}"
        )
    frames.sort(key=lambda p: int(p.stem))
    ids = [int(p.stem) for p in frames]
    if ids != list(range(len(frames))):
        raise ValueError(
            f"MGIT {name}: frames must be unique and contiguous from 000000; got {ids[:4]} ... {ids[-4:]}"
        )
    return [str(p.resolve()) for p in frames]


def _language(root: Path, name: str, mode: str) -> tuple[str, str]:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise RuntimeError(
            "MGIT language annotations require openpyxl. Install it in the evaluation "
            "environment with: python -m pip install openpyxl"
        ) from exc
    annotation = _one_existing(
        [
            root / "mgit_nlp" / f"{name}.xlsx",
            root / "attribute" / "mgit_nlp" / f"{name}.xlsx",
        ],
        f"{name} language workbook (copy the official mgit_nlp directory into the dataset root)",
    )
    workbook = load_workbook(annotation, read_only=True, data_only=True)
    try:
        rows = iter(workbook.worksheets[0].iter_rows(values_only=True))
        header = next(rows, ())
        columns = {
            str(value).strip().lower(): i
            for i, value in enumerate(header)
            if value is not None
        }
        if not {"level", "description"}.issubset(columns):
            raise ValueError(
                f"MGIT {name}: workbook needs level and description columns"
            )
        selected = []
        level = "action" if mode == "first-action" else "story"
        if mode == "first-action" and "start_frame" not in columns:
            raise ValueError(f"MGIT {name}: first-action requires start_frame column")
        for row in rows:
            get = lambda key: row[columns[key]] if columns[key] < len(row) else None
            if str(get("level")).strip().lower() != level:
                continue
            if mode == "first-action":
                try:
                    start = float(get("start_frame"))
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"MGIT {name}: invalid action start_frame"
                    ) from exc
                if not math.isfinite(start) or start < 0 or not start.is_integer():
                    raise ValueError(f"MGIT {name}: invalid action start_frame")
                if start != 0:
                    continue
            selected.append(get("description"))
        label = (
            "first action starting at frame 0" if mode == "first-action" else "story"
        )
        if len(selected) != 1:
            raise ValueError(
                f"MGIT {name}: expected exactly one {label} row, found {len(selected)}"
            )
        text = selected[0]
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"MGIT {name}: empty {label} description")
        # Both selected protocols keep this one description for the WHOLE video.
        # Never truncate frames at the first action's end or load later actions.
        # Do not trim or validate video length against story time metadata:
        # official 366 has empty story boundaries and 255 has a story/action
        # end-frame disagreement. A story is static throughout NL-only OPE;
        # frame filenames and val GT/visibility counts establish alignment.
        return text.strip(), str(annotation.resolve())
    finally:
        workbook.close()


def _binary_attribute(path: Path, frame_count: int) -> list[int]:
    if not path.is_file():
        raise FileNotFoundError(
            f"MGIT validation requires the official attribute file: {path}"
        )
    with path.open(newline="", encoding="utf-8-sig") as handle:
        values = [
            value.strip()
            for row in csv.reader(handle)
            for value in row
            if value.strip()
        ]
    if len(values) != frame_count or any(value not in {"0", "1"} for value in values):
        raise ValueError(
            f"MGIT attribute {path} must have {frame_count} binary frame flags"
        )
    return [int(value) for value in values]


def _validate_groundtruth(
    path: Path, frame_count: int, absent: list[int], shotcut: list[int]
) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing MGIT validation XYWH ground truth: {path}")
    count = 0
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for index, row in enumerate(csv.reader(handle)):
            if len(row) != 4:
                raise ValueError(
                    f"MGIT ground truth {path}:{index + 1} must have exactly four XYWH values"
                )
            try:
                box = [float(value) for value in row]
            except ValueError as exc:
                raise ValueError(
                    f"Invalid MGIT ground truth {path}:{index + 1}"
                ) from exc
            if index >= frame_count:
                raise ValueError(
                    f"MGIT ground truth {path} has more than {frame_count} rows"
                )
            if (
                not absent[index]
                and not shotcut[index]
                and (
                    not all(math.isfinite(value) for value in box)
                    or box[2] <= 0
                    or box[3] <= 0
                )
            ):
                raise ValueError(
                    f"MGIT visible frame {path}:{index + 1} has invalid XYWH annotation"
                )
            count += 1
    if count != frame_count:
        raise ValueError(
            f"MGIT ground truth {path} has {count} rows for {frame_count} frames"
        )


def load_mgit(
    root: Path, split: str = "test", language_mode: str = "first-action"
) -> list[dict]:
    """Load the complete official test30 or val15 split; never provide GT init.

    The returned ``language`` defaults to the first action and remains fixed
    throughout the entire sequence. Explicit ``story`` reproduces the earlier
    experiment. ``groundtruth`` and attribute files are
    scorer-only metadata. The inference runner must only consume images and
    language. Missing sequences fail the load instead of silently shrinking the
    benchmark. Test ground truth is always None because official test labels are
    withheld, including when sparse restart annotations exist on disk.
    """
    if split not in {"test", "val"}:
        raise ValueError(
            "MGIT evaluation supports only the official tiny 'test' or 'val' split"
        )
    if language_mode not in {"first-action", "story"}:
        raise ValueError("MGIT language mode must be first-action or story")
    root = Path(root).expanduser().resolve()
    names = json.loads((SPLIT_DIR / f"mgit_{split}.json").read_text(encoding="utf-8"))
    expected_count = 30 if split == "test" else 15
    if len(names) != expected_count or len(set(names)) != expected_count:
        raise ValueError(f"Corrupted MGIT {split} split manifest")
    sequences = []
    for name in names:
        images = _images(root, split, name)
        language, language_source = _language(root, name, language_mode)
        sequence = {
            "name": name,
            "images": images,
            "language": language,
            "language_protocol": f"{language_mode}-static",
            "language_source": language_source,
            "split": split,
            "groundtruth": None,
            "gt_start": 0,
            "gt_count": None,
        }
        if split == "val":
            absent_path = root / "attribute" / "absent" / f"{name}.txt"
            shotcut_path = root / "attribute" / "shotcut" / f"{name}.txt"
            absent = _binary_attribute(absent_path, len(images))
            shotcut = _binary_attribute(shotcut_path, len(images))
            gt = root / "attribute" / "groundtruth" / f"{name}.txt"
            _validate_groundtruth(gt, len(images), absent, shotcut)
            sequence.update(
                groundtruth=str(gt.resolve()),
                gt_count=len(images),
                absent=str(absent_path.resolve()),
                shotcut=str(shotcut_path.resolve()),
            )
        sequences.append(sequence)
    return sequences
