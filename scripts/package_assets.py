"""Maintainer tool: assemble pinned inference weights for Hugging Face publication.

Copies only manifest-listed files. No machine-specific source path is recorded.
"""

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference.common import sha256
from scripts.verify_assets import verify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local-tracker", type=Path, required=True)
    p.add_argument("--semantic-grounder", type=Path, required=True)
    p.add_argument("--torch-home", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("Choose a new output directory")
    d = json.loads((ROOT / "inference/releases/single_gpu.json").read_text())
    plans = []
    for e in d["assets"] + d["shared"]:
        k = e["kind"]
        src = (
            a.local_tracker
            if k == "fast"
            else a.torch_home / e["relative"]
            if k == "torch"
            else a.semantic_grounder / e["relative"]
        )
        rel = (
            Path("local_tracker.bin")
            if k == "fast"
            else Path("torch" if k == "torch" else "semantic_grounder") / e["relative"]
        )
        if sha256(src) != e["sha256"]:
            raise ValueError("Source hash mismatch: " + str(src))
        plans.append((src, rel))
    for src, rel in plans:
        dest = a.output / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    verify(a.output)


if __name__ == "__main__":
    main()
