"""Decode all video frames in order, preserving original resolution."""

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--language", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if not a.language.strip():
        p.error("Target language cannot be empty")
    if a.output.exists():
        p.error("Choose a new output directory")
    import cv2

    cap = cv2.VideoCapture(str(a.video))
    if not cap.isOpened():
        raise ValueError("Cannot open video")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = a.output / "frames"
    frames.mkdir(parents=True)
    count = 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            count += 1
            if not cv2.imwrite(str(frames / f"{count:08d}.png"), image):
                raise IOError("Cannot save frame")
    finally:
        cap.release()
    if count < 2 or (expected > 0 and count != expected):
        raise ValueError(
            f"Incomplete video decoding: decoded={count}, container={expected}"
        )
    (a.output / "language.txt").write_text(a.language.strip() + "\n")
    (a.output / "video.json").write_text(
        json.dumps(dict(frames=count, source_fps=fps), indent=2) + "\n"
    )
    print(f"Decoded {count} frames at {fps:g} source FPS; resolution unchanged")


if __name__ == "__main__":
    main()
