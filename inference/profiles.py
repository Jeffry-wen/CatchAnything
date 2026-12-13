"""Deployment profiles for CatchAnything and CatchAnything-Accelerate."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILES = json.loads((ROOT / "inference/profiles.json").read_text())


def options(profile):
    s = PROFILES[profile]
    return dict(
        profile=profile,
        variant="catchanything",
        preset=s["preset"],
        fast_compile=s.get("fast_compile", False),
        single_gpu=s["single_gpu"],
        pipeline_optimized=True,
        system_optimized=True,
        png_workers=8,
        jpeg_batch=4,
        fast_cpu_threads=2,
        slow_cpu_threads=0,
        slow_fraction=0.1,
        instant_threshold=s.get("instant_threshold", 0.75),
        confidence_mean_threshold=0.75,
        confidence_mean_window=50,
        replay_max_steps=s["replay_max_steps"],
        replay_cache_frames=s["replay_cache_frames"],
        release_manifest=str(ROOT / "inference/releases" / (profile + ".json")),
        tracker_name=s["name"],
        scoring_protocol="auto",
    )


def validate_profile(args):
    expected = options(args.profile)
    for key in (
        "variant",
        "preset",
        "single_gpu",
        "replay_max_steps",
        "replay_cache_frames",
        "pipeline_optimized",
        "system_optimized",
        "tracker_name",
        "confidence_mean_threshold",
        "confidence_mean_window",
    ):
        if getattr(args, key) != expected[key]:
            raise ValueError(f"{args.profile}: {key} must be {expected[key]!r}")
    release = json.loads(Path(args.release_manifest).read_text())
    if release["memory_visual_cache"] != PROFILES[args.profile]["memory_visual_cache"]:
        raise ValueError("Memory cache configuration mismatch")
