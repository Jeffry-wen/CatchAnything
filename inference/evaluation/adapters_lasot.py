"""LaSOT language-only evaluation catalogs, with fixed benchmark test splits.

Ground-truth files are exposed solely to the scorer. They must not be passed to
the tracking system for initialization or recovery. See docs/DATASETS.md for
the pinned split provenance and the difference from historical BBox scorers.
"""

from __future__ import annotations

from pathlib import Path
import re


_SPLITS = Path(__file__).resolve().parent / "splits"


def _sequence_names(dataset: str, count: int) -> list[str]:
    names = (_SPLITS / f"{dataset}_test.txt").read_text(encoding="utf-8").splitlines()
    if (
        len(names) != count
        or len(set(names)) != count
        or any(not n.strip() for n in names)
    ):
        raise ValueError(
            f"Invalid pinned {dataset} test list: expected {count} unique sequences"
        )
    return names


def _require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required LaSOT evaluation file is missing: {path}")
    return path


def _check_flags(path: Path, count: int) -> None:
    text = _require_file(path).read_text(encoding="utf-8-sig").strip()
    values = [token for token in re.split(r"[,\s]+", text) if token]
    try:
        flags = [float(value) for value in values]
    except ValueError as exc:
        raise ValueError(f"Invalid visibility labels in {path}") from exc
    if len(flags) != count or any(flag not in (0.0, 1.0) for flag in flags):
        raise ValueError(
            f"Expected {count} binary visibility labels in {path}; got {len(flags)}"
        )


def _load(root: Path, dataset: str, count: int, split: str) -> list[dict]:
    if split != "test":
        raise ValueError(
            f"{dataset} evaluation supports the fixed test split only; got {split!r}"
        )
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root is missing: {root}")
    entries = []
    for name in _sequence_names(dataset, count):
        category = name.rsplit("-", 1)[0]
        # Original distribution: root/category/sequence. Flat test-only copies
        # are accepted without changing sequence identities or the fixed list.
        nested, flat = root / category / name, root / name
        sequence = nested if nested.is_dir() else flat
        if not sequence.is_dir():
            raise FileNotFoundError(
                f"Missing official {dataset} test sequence {name}: tried {nested} and {flat}"
            )
        gt = _require_file(sequence / "groundtruth.txt")
        gt_lines = [
            line
            for line in gt.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        if not gt_lines:
            raise ValueError(f"Empty ground-truth file: {gt}")
        n = len(gt_lines)
        language = (
            _require_file(sequence / "nlp.txt").read_text(encoding="utf-8-sig").strip()
        )
        if not language:
            raise ValueError(f"Empty NL annotation: {sequence / 'nlp.txt'}")
        # Deliberately enumerate annotation-aligned frames, rather than all jpgs.
        # LaSOT monkey-17 has extra distributed images after the official GT end.
        images = [
            str(_require_file(sequence / "img" / f"{i:08d}.jpg"))
            for i in range(1, n + 1)
        ]
        full_occlusion, out_of_view = (
            sequence / "full_occlusion.txt",
            sequence / "out_of_view.txt",
        )
        _check_flags(full_occlusion, n)
        _check_flags(out_of_view, n)
        entries.append(
            {
                "name": name,
                "images": images,
                "language": language,
                "groundtruth": str(gt),
                "gt_start": 0,
                "gt_count": n,
                "full_occlusion": str(full_occlusion),
                "out_of_view": str(out_of_view),
            }
        )
    return entries


def load_lasot(root: Path, split: str = "test") -> list[dict]:
    """Load exactly the official 280-sequence LaSOT Protocol-II test split."""
    return _load(root, "lasot", 280, split)


def load_lasot_ext(root: Path, split: str = "test") -> list[dict]:
    """Load all 150 extension sequences (15 unseen categories, 10 each)."""
    return _load(root, "lasot_ext", 150, split)
