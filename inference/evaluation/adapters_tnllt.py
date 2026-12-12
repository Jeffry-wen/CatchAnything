"""Pinned official TNLLT test50; first static NL only, GT stays in scorer."""

from pathlib import Path
import numpy as np
from .data import read_boxes

SPLIT = Path(__file__).parent / "splits/tnllt_test.txt"


def load_tnllt(root, split="test"):
    if split != "test":
        raise ValueError("TNLLT evaluation supports official test50 only")
    names = SPLIT.read_text().splitlines()
    if len(names) != 50 or len(set(names)) != 50:
        raise ValueError("Invalid pinned TNLLT test50")
    entries = []
    for name in names:
        d = Path(root) / name
        gt = d / "groundtruth.txt"
        vis = d / "absent_label.txt"
        lang = d / "language.txt"
        for p in (gt, vis, lang):
            if not p.is_file():
                raise FileNotFoundError(p)
        boxes = read_boxes(gt)
        flags = np.atleast_1d(np.loadtxt(vis)).reshape(-1)
        if len(flags) != len(boxes) or not np.isin(flags, [0, 1]).all():
            raise ValueError("Invalid TNLLT visibility: " + name)
        if not np.isfinite(boxes).all() or np.any(boxes[flags == 1, 2:] <= 0):
            raise ValueError("Invalid visible TNLLT GT: " + name)
        images = sorted(
            p
            for p in (d / "imgs").iterdir()
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")
        )
        if len(images) != len(boxes) or any(not p.stem.isdigit() for p in images):
            raise ValueError("Frame count/naming mismatch: " + name)
        images.sort(key=lambda p: int(p.stem))
        if [int(p.stem) for p in images] != list(range(1, len(boxes) + 1)):
            raise ValueError("Noncontiguous TNLLT frames: " + name)
        lines = lang.read_text(encoding="utf-8-sig").splitlines()
        if not lines or not lines[0].strip():
            raise ValueError("Empty TNLLT initial language: " + name)
        entries.append(
            dict(
                name=name,
                images=[str(p.resolve()) for p in images],
                language=lines[0].strip(),
                language_source=str(lang.resolve()),
                language_protocol="official-first-line-static",
                groundtruth=str(gt.resolve()),
                target_visible=str(vis.resolve()),
                gt_start=0,
                gt_count=len(boxes),
                split="test",
            )
        )
    return entries
