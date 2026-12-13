"""Official RGB test780 + original static language. Never use root preview JPEG."""

from pathlib import Path
import json, re
import numpy as np
from .data import read_boxes


def load_webuav(root, split="test"):
    if split != "test":
        raise ValueError("WebUAV adapter supports official test780 only")
    root = Path(root)
    if (root / "Test").is_dir():
        root = root / "Test"
    names = json.loads((Path(__file__).parent / "splits/webuav_test.json").read_text())
    actual = sorted(p.name for p in root.iterdir() if p.is_dir())
    if actual != names:
        raise ValueError(
            "WebUAV test split mismatch: missing/extra sequence directories"
        )
    entries = []
    for name in names:
        seq = root / name
        gt = seq / "groundtruth_rect.txt"
        absent = seq / "absent.txt"
        language = seq / "language.txt"
        boxes = read_boxes(gt)
        flags = np.loadtxt(absent, delimiter=",", ndmin=1).reshape(-1)
        if len(flags) != len(boxes) or not np.isin(flags, [0, 1]).all():
            raise ValueError("GT/absence mismatch: " + name)
        if not np.isfinite(boxes).all() or (boxes[:, 2:] < 0).any():
            raise ValueError("Invalid XYWH annotation: " + name)
        images = sorted((seq / "img").glob("*.jpg"))
        if len(images) != len(boxes) or [p.name for p in images] != [
            f"{i:06d}.jpg" for i in range(1, len(boxes) + 1)
        ]:
            raise ValueError("Frame count/order mismatch: " + name)
        text = language.read_text(encoding="utf-8-sig").strip()
        if not text:
            raise ValueError("Empty language: " + name)
        entries.append(
            dict(
                name=name,
                images=[str(p.resolve()) for p in images],
                language=text,
                language_source=str(language.resolve()),
                language_protocol="official-single-static-description",
                groundtruth=str(gt.resolve()),
                absent=str(absent.resolve()),
                gt_start=0,
                gt_count=len(boxes),
                split="test",
                frame_protocol="official-img-folder-1-based-files",
                distributed_preview_used=False,
            )
        )
    return entries
