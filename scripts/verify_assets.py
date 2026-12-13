"""Check the full inference artifact independently of any dataset or GPU."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference.common import sha256


def verify(root):
    root = Path(root).resolve()
    manifest = json.loads((ROOT / "inference/releases/single_gpu.json").read_text())
    checked = 0
    for item in manifest["assets"] + manifest["shared"]:
        kind = item["kind"]
        file = (
            root / "local_tracker.bin"
            if kind == "fast"
            else root / "torch" / item["relative"]
            if kind == "torch"
            else root / "semantic_grounder" / item["relative"]
        )
        if not file.is_file():
            raise FileNotFoundError(file)
        if sha256(file) != item["sha256"]:
            raise ValueError("Checkpoint identity mismatch: " + str(file))
        checked += 1
    print(json.dumps(dict(status="PASS", verified_files=checked)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "weights")
    verify(p.parse_args().root)
