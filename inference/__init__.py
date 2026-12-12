"""Inference-only entry points and dependency paths, also used by spawned workers."""

from pathlib import Path
import sys
import os

ROOT = Path(__file__).resolve().parents[1]
for path in (
    ROOT / "third_party/Embodied",
    Path(os.environ.get("INFERENCE_DEPS", ROOT / ".runtime/inference_deps")),
):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
