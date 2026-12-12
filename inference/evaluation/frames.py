"""Portable RGB folder input, with one unchanged natural-language description."""

from pathlib import Path
import re


def load_frames(root):
    root = Path(root).resolve()
    language = root / "language.txt"
    if not language.is_file():
        raise FileNotFoundError(language)
    images = sorted(
        (
            p
            for p in (root / "frames").iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
        ),
        key=lambda p: [
            int(v) if v.isdigit() else v for v in re.split(r"(\d+)", p.name)
        ],
    )
    if len(images) < 2:
        raise ValueError("Need at least two RGB frames")
    return [
        dict(
            name=root.name,
            images=[str(p) for p in images],
            language=language.read_text().strip(),
            groundtruth=None,
            language_source=str(language),
        )
    ]
