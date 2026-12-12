"""Download an immutable public artifact and verify its pinned contents."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact", choices=["weights", "environment"], default="weights")
    p.add_argument("--config", type=Path, default=ROOT / "configs/downloads.json")
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())[a.artifact]
    if any(not cfg.get(k) or "<" in cfg[k] for k in ("repo_id", "revision")):
        p.error(
            "Download is not yet published. Fill repo_id and immutable revision in configs/downloads.json."
        )
    if len(cfg["revision"]) != 40:
        p.error("Pin a full Hugging Face commit hash, not main or a mutable tag")
    target = ROOT / ("weights" if a.artifact == "weights" else "environment")
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=cfg["repo_id"],
        revision=cfg["revision"],
        local_dir=target,
        allow_patterns=cfg["patterns"],
    )
    from inference.common import sha256

    if a.artifact == "weights":
        from scripts.verify_assets import verify

        verify(target)
    else:
        if (
            not cfg.get("sha256")
            or sha256(target / "catchanything.sif") != cfg["sha256"]
        ):
            raise ValueError("Environment image hash is missing or mismatched")
    print("Verified", a.artifact)


if __name__ == "__main__":
    main()
