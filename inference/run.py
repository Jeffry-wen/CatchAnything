"""Public entry: python -m inference.run --profile single_gpu --dataset tnl2k ..."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from inference.profiles import PROFILES, ROOT, options


def scoring_options(dataset):
    if dataset in ("frames", "mgit"):
        return ("auto",)
    if dataset == "webuav":
        return ("auto", "strict-nl", "webuav-official")
    options = ("auto", "mvlm-default", "strict-nl")
    return options + ("webuot-official",) if dataset == "webuot" else options


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=PROFILES, required=True)
    p.add_argument(
        "--dataset",
        choices=[
            "tnl2k",
            "lasot",
            "lasot-ext",
            "otb99-lang",
            "webuot",
            "webuav",
            "tnllt",
            "frames",
            "mgit",
        ],
        required=True,
    )
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--gpus",
        required=True,
        help="Single GPU per worker, or consecutive fast/slow pairs",
    )
    p.add_argument(
        "--fast-compile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Single GPU compiles Local Tracker by default",
    )
    p.add_argument("--instant-threshold", type=float, default=None)
    p.add_argument("--max-sequences", type=int, default=0)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument(
        "--manifest", type=Path, help="Optional official sequence-name subset"
    )
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--mgit-language", choices=("first-action", "story"))
    p.add_argument(
        "--scoring-protocol",
        choices=(
            "auto",
            "mvlm-default",
            "strict-nl",
            "webuot-official",
            "webuav-official",
        ),
        default="auto",
    )
    a = p.parse_args()
    if a.mgit_language and a.dataset != "mgit":
        p.error("--mgit-language requires --dataset mgit")
    if a.max_sequences < 0 or a.max_frames < 0 or a.max_frames == 1:
        p.error("Use nonnegative limits and at least two frames for clipped inference")
    if a.profile == "dual_gpu_trt" and a.fast_compile:
        p.error("TensorRT and torch.compile cannot be used together")
    if a.scoring_protocol not in scoring_options(a.dataset):
        p.error(f"{a.scoring_protocol} cannot score {a.dataset}")
    import math

    if a.instant_threshold is None:
        a.instant_threshold = options(a.profile)["instant_threshold"]

    if not math.isfinite(a.instant_threshold) or not 0 < a.instant_threshold <= 1:
        p.error("threshold must be finite in (0,1]")
    ids = a.gpus.split(",")
    width = 1 if PROFILES[a.profile]["single_gpu"] else 2
    if (
        len(ids) % width
        or len(set(ids)) != len(ids)
        or not all(x.isdigit() for x in ids)
    ):
        p.error("Invalid GPU groups")
    output = a.output.expanduser().resolve()
    root = a.dataset_root.expanduser().resolve()
    if output.exists():
        p.error(
            "Use a fresh output directory; existing predictions are never overwritten"
        )
    if not root.is_dir():
        p.error("Dataset root does not exist")
    output.mkdir(parents=True)
    cfg = options(a.profile)
    cfg.update(
        dataset=a.dataset,
        dataset_root=str(root),
        output=str(output),
        gpus=a.gpus,
        instant_threshold=a.instant_threshold,
        max_sequences=a.max_sequences,
        max_frames=a.max_frames,
        scoring_protocol=a.scoring_protocol,
        mgit_language=a.mgit_language or "first-action",
    )
    if a.fast_compile is not None:
        cfg["fast_compile"] = a.fast_compile
    if a.manifest:
        cfg["manifest"] = str(a.manifest.expanduser().resolve())
    conf = output / "effective_config.json"
    conf.write_text(json.dumps(cfg, indent=2) + "\n")
    env = dict(
        os.environ,
        DATA_DIR=str(root),
        OUTPUT_DIR=str(output),
    )
    if a.check_only:
        env["GPUS"] = "none"
    cmd = [sys.executable]
    cmd += ["-m", "inference.benchmark", "--config", str(conf)]
    if a.check_only:
        cmd.append("--check-only")
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
