"""Shared model arguments for the released inference pipeline."""

import argparse
import json
import os
from pathlib import Path
from inference.common import ROOT


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=["catchanything"], default="catchanything")
    paths = dict(
        dataset_root="data",
        slow_checkpoint="weights/semantic_grounder",
        lorat_root="third_party/LoRAT",
        torch_home="weights/torch",
        fast_weights="weights/local_tracker.bin",
        fast_checkpoint="weights/local_tracker.bin",
        head_checkpoint="weights/local_tracker.bin",
        slow_weights="weights/semantic_grounder",
        fast_engine="weights/engines/local_tracker/lorat.engine",
        qwen_engine="weights/engines/semantic_grounder/prefill.engine",
    )
    envs = dict(
        lorat_root="LORAT_ROOT",
        torch_home="CATCHANYTHING_TORCH_HOME",
        fast_weights="FAST_CHECKPOINT",
        slow_weights="SLOW_CHECKPOINT",
        fast_engine="FAST_ENGINE",
        qwen_engine="SLOW_ENGINE",
    )
    for key, default in paths.items():
        p.add_argument(
            "--" + key.replace("_", "-"),
            type=Path,
            default=Path(os.environ.get(envs.get(key, "_UNSET"), ROOT / default)),
        )
    p.add_argument("--lorat-weight", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--release-manifest", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--preset", choices=["full", "graph"], default="graph")
    p.add_argument(
        "--fast-compile", action=argparse.BooleanOptionalAction, default=None
    )
    for key in (
        "single_gpu",
        "io_optimized",
        "experimental_input_cache",
        "experimental_relaxed_sync",
        "persistent_main_cpu",
        "check_only",
    ):
        p.add_argument("--" + key.replace("_", "-"), action="store_true")
    for key in ("pipeline_optimized", "system_optimized"):
        p.add_argument(
            "--" + key.replace("_", "-"),
            action=argparse.BooleanOptionalAction,
            default=True,
        )
    for key, default in dict(
        png_workers=8,
        jpeg_batch=4,
        fast_cpu_threads=2,
        slow_cpu_threads=0,
        max_sequences=0,
        max_frames=0,
    ).items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    for key in (
        "replay_cache_frames",
        "replay_max_steps",
        "confidence_mean_window",
        "fast_main_cpu",
    ):
        p.add_argument("--" + key.replace("_", "-"), type=int)
    for key in ("confidence_mean_threshold", "python_switch_interval"):
        p.add_argument("--" + key.replace("_", "-"), type=float)
    for key in ("fast_cpu_affinity", "slow_cpu_affinity"):
        p.add_argument("--" + key.replace("_", "-"))
    return p


def resolve_gate_defaults(a):
    defaults = dict(
        confidence_mean_threshold=0.75,
        confidence_mean_window=50,
        replay_cache_frames=512,
        replay_max_steps=10,
    )
    if a.release_manifest:
        defaults.update(
            {
                k: v
                for k, v in json.loads(Path(a.release_manifest).read_text())
                .get("parameters", {})
                .items()
                if k in defaults
            }
        )
    for k, v in defaults.items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    return a


def resolve_defaults(a):
    resolve_gate_defaults(a)
    a.slow_checkpoint = a.slow_weights
    a.fast_checkpoint = a.fast_weights
    a.lorat_weight = a.fast_weights
    a.io_optimized = a.pipeline_optimized
    from inference.compile_policy import fast_compile_enabled

    a.fast_compile = fast_compile_enabled(a)
    if a.single_gpu and (a.slow_cpu_threads or a.slow_cpu_affinity):
        raise ValueError("Single GPU shares the process CPU scheduling")
    return a
