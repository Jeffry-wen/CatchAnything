"""Audit a completed public run against the recorded deployment and raw outputs."""

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference.common import sha256
from inference.profiles import PROFILES


def require(ok, label):
    if not ok:
        raise ValueError("Run validation failed: " + label)


def validate(directory):
    directory = Path(directory)

    def read(filename):
        return json.loads((directory / filename).read_text())

    status = read("status.json")
    require(status["status"] == "complete", "run did not finish")
    config = read("effective_config.json")
    profile = config["profile"]
    spec = PROFILES[profile]
    identity = read("model_identity.json")
    pinned = json.loads((ROOT / "inference/releases" / (profile + ".json")).read_text())
    require(identity["profile"] == profile, "profile")
    hashes = sorted(e["sha256"] for e in pinned["shared"] + pinned["assets"])
    require(sorted(identity["verified_assets"].values()) == hashes, "model identities")
    require(
        identity["memory_visual_cache"] == spec["memory_visual_cache"], "memory cache"
    )
    require(not identity["mean_gate_enabled"], "mean gate")
    require(identity["startup_execution"] == spec["startup"], "startup")
    bundle = read("result.json")
    require(
        bundle["raw_predictions"]
        and not bundle["first_frame_gt_replaced"]
        and not bundle["gt_used_for_initialization"],
        "raw prediction protocol",
    )
    require(len(bundle["sequences"]) == status["sequences"] > 0, "sequence count")
    total = 0
    initialized = 0
    compiled = config["fast_compile"]
    backend = (
        ("compiled_graph" if compiled else "native_graph")
        if spec["single_gpu"]
        else "tensorrt"
    )
    for seq in bundle["sequences"]:
        name = seq["name"]
        row = seq["summary"]
        n = row["processed_frames"]
        require(
            len(seq["predictions_xywh"])
            == len(seq["frame_seconds"])
            == len(seq["frame_paths"])
            == n
            > 0,
            name + " alignment",
        )
        require(
            all(math.isfinite(t) and t > 0 for t in seq["frame_seconds"]),
            name + " timestamps",
        )
        require(not row["dropped_frames"], name + " dropped frames")
        path = directory / seq["source_files"][".boxes.txt"]
        require(
            sha256(path) == seq["prediction_sha256"], name + " prediction file changed"
        )
        total += n
        if row["initialization_frame"] is None:
            continue
        initialized += 1
        require(row["backend"]["backend"] == backend, name + " Local Tracker backend")
        require(
            row["main_instant_confidence_max"] == config["instant_threshold"]
            and not row["pre_replay_gate"],
            name + " takeover",
        )
        require(
            row["replay_image_storage"].startswith(spec["replay_storage"] + "-"),
            name + " history",
        )
        for key in ("replay_max_steps", "replay_cache_frames"):
            require(row[key] == spec[key], name + " " + key)
    if bundle["dataset"] != "frames":
        performance = read("performance.json")
        require(
            total == performance["frames"]
            and not performance["raw_first_frame_gt_replaced"],
            "scoring",
        )
    return dict(
        status="pass",
        profile=profile,
        dataset=bundle["dataset"],
        full_benchmark=bundle["full_benchmark"],
        sequences=status["sequences"],
        initialized=initialized,
        frames=total,
        expected_backend=backend,
        threshold=config["instant_threshold"],
        verified_files=len(hashes),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    print(json.dumps(validate(parser.parse_args().run), indent=2))
