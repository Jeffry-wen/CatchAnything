"""Render actual raw predictions; never overwrite the first frame with ground truth."""

import argparse
import json
import math
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sequence")
    p.add_argument("--fps", type=float)
    a = p.parse_args()
    if a.output.exists():
        p.error("Choose a new output video path")
    import cv2

    result = json.loads((a.run / "result.json").read_text())
    sequences = result["sequences"]
    if a.sequence:
        sequences = [s for s in sequences if s["name"] == a.sequence]
    if len(sequences) != 1:
        p.error("Select one sequence using --sequence")
    seq = sequences[0]
    source = Path(seq["frame_paths"][0]).parents[1] / "video.json"
    fps = a.fps or (
        json.loads(source.read_text()).get("source_fps") if source.exists() else None
    )
    if fps is None:
        p.error("Dataset playback needs an explicit --fps (capture FPS is not assumed)")
    if not math.isfinite(fps) or fps <= 0:
        p.error("FPS must be positive and finite")
    first = cv2.imread(seq["frame_paths"][0])
    if first is None:
        raise FileNotFoundError(seq["frame_paths"][0])
    h, w = first.shape[:2]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(a.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
    )
    if not writer.isOpened():
        raise RuntimeError("Video writer could not open")
    try:
        for i, (path, box) in enumerate(
            zip(seq["frame_paths"], seq["predictions_xywh"])
        ):
            im = cv2.imread(path)
            if im is None or im.shape[:2] != (h, w):
                raise ValueError("Missing frame or changing video dimensions")
            if (
                box
                and all(v is not None and math.isfinite(v) for v in box)
                and min(box[2:]) > 0
            ):
                x, y, bw, bh = box
                cv2.rectangle(
                    im,
                    (round(x), round(y)),
                    (round(x + bw), round(y + bh)),
                    (70, 205, 70),
                    2,
                )
            cv2.putText(
                im,
                f"CatchAnything  |  frame {i + 1}",
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )
            writer.write(im)
    finally:
        writer.release()
    print(a.output)


if __name__ == "__main__":
    main()
