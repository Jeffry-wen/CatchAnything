"""Fixed test splits for language-only TNL2K and OTB99-Lang tracking.

Only paths to annotations leave this module: ground truth is for scoring, never
for initialization. Language is read verbatim (whitespace-normalized); no saved
grounding predictions or alternate rewritten descriptions are used.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re


_PROJECT = Path(__file__).resolve().parents[1]
_TNL_MANIFEST = _PROJECT / "configs" / "tnl2k_test_full.tsv"
_OTB_MANIFEST = Path(__file__).with_name("splits") / "otb99_lang_test.json"
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def _test_only(split: str) -> None:
    if split != "test":
        raise ValueError(
            "Only the official test split is supported for this NL evaluation"
        )


def _language(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing natural-language annotation: {path}")
    text = " ".join(path.read_text(encoding="utf-8-sig").split())
    if not text:
        raise ValueError(f"Empty natural-language annotation: {path}")
    return text


def _required_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing evaluation file: {path}")
    return str(path)


def _natural_key(path: Path) -> tuple:
    return tuple(
        (0, int(s)) if s.isdigit() else (1, s.casefold())
        for s in re.split(r"(\d+)", path.name)
    )


def _tnl_test_names() -> list[str]:
    with _TNL_MANIFEST.open(encoding="utf-8", newline="") as handle:
        names = [row["sequence"] for row in csv.DictReader(handle, delimiter="\t")]
    if len(names) != 700 or len(set(names)) != 700:
        raise ValueError(
            "The frozen TNL2K test manifest must contain 700 unique sequences"
        )
    return names


def _tnl_sequence(root: Path, name: str) -> Path:
    # Both the original nested TNL2K distribution and flat test directories are
    # supported. Never discover a new split by globbing all sequence folders.
    bases = (root, root / "test", root / "TNL2K_test")
    candidates = {
        p.resolve()
        for base in bases
        for p in (base / name, base / Path(name).name)
        if (p / "imgs").is_dir()
    }
    if not candidates:
        raise FileNotFoundError(
            f"Missing official TNL2K test sequence {name!r} under {root}"
        )
    if len(candidates) != 1:
        raise ValueError(
            f"Ambiguous TNL2K test sequence {name!r}: {sorted(map(str, candidates))}"
        )
    return next(iter(candidates))


def load_tnl2k(root: Path, split: str = "test") -> list[dict]:
    """Load the frozen 700-test-sequence list, keeping the original language.txt.

    ``root`` can be the dataset root or its test directory. Frame/GT length
    validation belongs to the scoring/preflight layer; annotations are not read
    here. The returned names remain identical across flat and nested layouts.
    """
    _test_only(split)
    root = Path(root).expanduser().resolve()
    entries = []
    for name in _tnl_test_names():
        seq = _tnl_sequence(root, name)
        images = sorted(
            (
                p
                for p in (seq / "imgs").iterdir()
                if p.is_file() and p.suffix.casefold() in _IMAGE_SUFFIXES
            ),
            key=_natural_key,
        )
        if not images:
            raise FileNotFoundError(f"No TNL2K frames in {seq / 'imgs'}")
        # Numeric frame IDs must be unique, even when two extensions coexist.
        numeric = [int(p.stem) for p in images if p.stem.isdigit()]
        if len(numeric) != len(set(numeric)):
            raise ValueError(f"Duplicate frame IDs in {seq / 'imgs'}")
        entries.append(
            {
                "name": name,
                "images": list(map(str, images)),
                "language": _language(seq / "language.txt"),
                "groundtruth": _required_file(seq / "groundtruth.txt"),
                "gt_start": 0,
                "gt_count": None,
            }
        )
    return entries


def _otb_test_spec() -> list[dict]:
    spec = json.loads(_OTB_MANIFEST.read_text(encoding="utf-8"))
    sequences = spec["sequences"]
    if len(sequences) != 48 or len({s["name"] for s in sequences}) != 48:
        raise ValueError(
            "OTB99-Lang official test split must contain 48 unique sequences"
        )
    return sequences


def load_otb99_lang(root: Path, split: str = "test") -> list[dict]:
    """Load the official 48 sequences, with exact image ranges and target IDs.

    The first GT row corresponds to the first selected image, even when its
    filename starts at 0247 (BlurCar1). The ``startFrame`` offset must therefore
    never be applied a second time to GT rows. OTB training sequences, including
    David, are deliberately absent from this test manifest.
    """
    _test_only(split)
    root = Path(root).expanduser().resolve()
    entries = []
    for spec in _otb_test_spec():
        omit = int(spec.get("initOmit", 0))
        images = [
            root / "OTB_videos" / spec["path"] / f"{i:0{spec['nz']}d}.{spec['ext']}"
            for i in range(spec["startFrame"] + omit, spec["endFrame"] + 1)
        ]
        for path in images:
            _required_file(path)
        language_path = root / "OTB_query_test" / f"{spec['name']}.txt"
        # The original OTB_sentences.zip names this query Human4.txt; the
        # pinned MVLM/SAVLT sequence ID is Human4_2 (the second target).
        if spec["name"] == "Human4_2" and not language_path.is_file():
            language_path = root / "OTB_query_test" / "Human4.txt"
        entries.append(
            {
                "name": spec["name"],
                "images": list(map(str, images)),
                "language": _language(language_path),
                "language_source": str(language_path),
                "groundtruth": _required_file(root / "OTB_videos" / spec["anno_path"]),
                "gt_start": omit,
                "gt_count": len(images),
            }
        )
    return entries
