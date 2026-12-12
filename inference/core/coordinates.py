from typing import Sequence, Tuple
import numpy as np


def _normalized_xyxy_to_pixel_xywh(
    box: Sequence[float], image_size: Tuple[int, int]
) -> np.ndarray:
    xyxy = np.asarray(box, dtype=np.float64)
    width, height = image_size
    scale = np.asarray((width, height, width, height), dtype=np.float64)
    xyxy = xyxy * scale
    return np.asarray(
        (xyxy[0], xyxy[1], xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]),
        dtype=np.float64,
    )
