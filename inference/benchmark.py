"""Run fixed NL-only benchmarks; model workers receive frames and language only."""

import argparse
import math
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from inference.common import atomic_json, sequence_key
from inference.evaluate import (
    parser as model_parser,
    resolve_defaults,
    resolve_gate_defaults,
)
from inference.evaluation.data import DATASETS, load_catalog, validate, prediction_path


def parser(dataset=None):
    p = model_parser()
    p.description = __doc__
    for action in p._actions:
        if action.dest in ("confidence_mean_threshold", "confidence_mean_window"):
            action.help = (
                "Diagnostic mean statistic only; never gates replay or takeover"
            )
    p.set_defaults(variant="catchanything", manifest=None)
    for action in p._actions:
        if action.dest == "variant":
            action.required = False
        if action.dest == "dataset_root":
            action.required = dataset is not None
            action.help = "Dataset root"
        if action.dest == "manifest":
            action.help = "Optional subset: one official sequence name per line (or index TAB name)"
    p.add_argument(
        "--dataset", choices=DATASETS, default=dataset, required=dataset is None
    )
    p.add_argument("--split", choices=("test", "val"), default="test")
    p.add_argument(
        "--mgit-language",
        choices=("first-action", "story"),
        default="first-action",
        help="MGIT only: one fixed first-action description (default), or one fixed story description",
    )
    p.add_argument(
        "--stage", choices=("prepare", "all", "infer", "score", "export"), default="all"
    )
    p.add_argument(
        "--gpus", default="0,1", help="Pairs of physical GPU IDs, e.g. 0,1,2,3"
    )
    p.add_argument(
        "--slow-fraction",
        type=float,
        default=0.1,
        help="Slow refresh interval as fraction of full original sequence length (0 < fraction <= 1)",
    )
    p.add_argument(
        "--tracker-name",
        default="CatchAnything",
        help="Name inside MGIT submission ZIP",
    )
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
        help="auto: MVLM 4186c8f with original GT; MGIT retains its separate official protocol",
    )
    p.add_argument(
        "--config",
        type=Path,
        help="JSON defaults; explicit CLI arguments take precedence",
    )
    p.add_argument("--worker-manifest", type=Path, help=argparse.SUPPRESS)
    p.add_argument(
        "--profile",
        choices=("dual_gpu_trt", "single_gpu"),
        required=True,
    )
    p.add_argument(
        "--instant-threshold",
        type=float,
        default=None,
        help="Ordinary post-replay MAIN instantaneous confidence threshold; strict less-than",
    )
    return p


def parse_args(dataset=None, argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path)
    (config, _) = pre.parse_known_args(argv)
    p = parser(dataset)
    defaults = []
    if config.config:
        options = json.loads(config.config.read_text())
        actions = {a.dest: a for a in p._actions}
        for key, value in options.items():
            if key not in actions or key in ("config", "worker_manifest", "help"):
                raise ValueError("Unsupported evaluation config key: " + key)
            if dataset and key == "dataset" and (value != dataset):
                raise ValueError("Config dataset conflicts with dataset entry point")
            action = actions[key]
            flag = "--" + key.replace("_", "-")
            if isinstance(value, bool):
                if isinstance(action, argparse.BooleanOptionalAction):
                    defaults.append(flag if value else "--no-" + key.replace("_", "-"))
                elif isinstance(action, argparse._StoreTrueAction):
                    if value:
                        defaults.append(flag)
                else:
                    raise ValueError("Expected a value, not boolean: " + key)
            elif value is not None:
                defaults.extend([flag, str(value)])
    args = p.parse_args(defaults + argv)
    if args.instant_threshold is None:
        from inference.profiles import options as profile_options

        args.instant_threshold = profile_options(args.profile)["instant_threshold"]
    if not math.isfinite(args.instant_threshold) or not 0 < args.instant_threshold <= 1:
        p.error("--instant-threshold must be finite and in (0,1]")
    if not 0 < args.slow_fraction <= 1:
        p.error("--slow-fraction must be in (0, 1]")
    try:
        resolve_gate_defaults(args)
    except ValueError as error:
        p.error(str(error))
    return args


def worker_arguments(a):
    result = []
    actions = {x.dest: x for x in parser()._actions}
    for key, value in vars(a).items():
        if (
            key
            in (
                "config",
                "worker_manifest",
                "check_only",
                "manifest",
                "gpus",
                "scoring_protocol",
            )
            or value is None
        ):
            continue
        flag = "--" + key.replace("_", "-")
        if value is False:
            if isinstance(actions[key], argparse.BooleanOptionalAction):
                result.append("--no-" + key.replace("_", "-"))
            continue
        result.append(flag)
        if value is not True:
            result.append(str(value))
    return result


def catalog(a):
    entries = load_catalog(
        a.dataset, a.dataset_root, a.split, mgit_language=a.mgit_language
    )
    benchmark_count = len(entries)
    if a.manifest:
        names = []
        for line in a.manifest.read_text().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.strip().split("\t")
            if fields[0] == "index":
                continue
            names.append(fields[-1])
        if not names or len(set(names)) != len(names):
            raise ValueError("Empty/duplicate subset manifest")
        by_name = {e["name"]: e for e in entries}
        unknown = set(names) - set(by_name)
        if unknown:
            raise ValueError("Names outside official split: " + str(sorted(unknown)))
        entries = [by_name[name] for name in names]
    if a.max_sequences:
        entries = entries[: a.max_sequences]
    validate(entries)
    metadata = dict(
        dataset=a.dataset,
        split=a.split,
        task="NL-only",
        protocol="nl-only-inference-v1",
        benchmark_sequences=benchmark_count,
        entries=entries,
        max_frames=a.max_frames,
        full_benchmark=len(entries) == benchmark_count and a.max_frames == 0,
        first_frame="actual_language_localization",
        input_to_model="RGB frames and static dataset language only",
        gt_used_for_initialization=False,
        gt_used_for_resets=False,
        language=(
            f"{a.mgit_language}-static"
            if a.dataset == "mgit"
            else "original dataset annotation"
        ),
        bbox_format="xywh, original dataset coordinates; no implicit offset conversion",
        schedule_length_source="full_original_sequence",
        manifest_subset=str(a.manifest) if a.manifest else None,
    )
    path = a.output / "dataset_manifest.json"
    if path.exists() and json.loads(path.read_text()) != metadata:
        raise ValueError(
            "Output contains a different dataset/split/frame limit; use a new output"
        )
    atomic_json(path, metadata)
    return metadata


def policy_overrides(a):
    from inference.profiles import PROFILES

    spec = PROFILES[a.profile]
    from inference.replay_storage import resolve_replay_storage

    storage = (
        resolve_replay_storage(a.dataset, "auto", a.replay_cache_frames)
        if a.profile == "single_gpu"
        else spec["replay_storage"]
    )
    result = dict(
        startup_mode=spec["startup"],
        replay_storage=storage,
        instant_threshold=a.instant_threshold,
        slow_fraction=a.slow_fraction,
        confidence_mean_threshold=a.confidence_mean_threshold,
        confidence_mean_window=a.confidence_mean_window,
        replay_max_steps=a.replay_max_steps,
        replay_cache_frames=a.replay_cache_frames,
    )
    return result


def model_config(a):
    if a.persistent_main_cpu:
        raise ValueError(
            "Persistent main CPU placement is currently validated only in inference.evaluate/launch"
        )
    from inference.profiles import PROFILES, validate_profile

    spec = PROFILES[a.profile]
    validate_profile(a)
    resolve_defaults(a)
    from inference.assets import configure

    identity = configure(a, validate_dataset=False)
    identity["evaluation_policy_overrides"] = policy_overrides(a)
    identity["system_version"] = spec["name"]
    identity["takeover_policy"] = "post_replay_main_instant_only"
    identity["mean_gate_enabled"] = False
    identity["instant_threshold"] = a.instant_threshold
    identity["takeover_policy_revision"] = "instant_only"
    identity["execution_variant"] = "CatchAnything"
    identity["single_gpu"] = a.single_gpu
    identity["slow_transport"] = (
        "same-process thread, independent CUDA stream, immutable image references"
        if a.single_gpu
        else "spawned process, separate GPU"
    )
    identity["policy_implementation"] = "inference.system.async_tracking"
    identity["startup_selection_policy"] = "max_dual_head_iou_text_box"
    identity["startup_variant"] = "sync_fixed5" if a.single_gpu else "async_fixed5"
    identity["startup_execution"] = spec["startup"]
    identity["slow_encoder_max_size"] = None
    identity["replay_image_storage"] = policy_overrides(a)["replay_storage"]
    identity["startup_fraction"] = None
    identity["startup_gap_bounds"] = [5, 5]
    execution_name = spec["name"]
    identity["execution_variant"] = execution_name
    identity["display_name"] = execution_name
    identity["profile"] = a.profile
    identity["fast_compile"] = a.fast_compile
    identity["compile_scope"] = "fast forward only" if a.fast_compile else None
    return identity


def timing_file(output, row):
    """Measured per-output wall time; EOF waiting remains a separate FPS statistic."""
    box_path = prediction_path(output, row["sequence"])
    prefix = box_path.name.removesuffix(".boxes.txt")
    initialization = [
        json.loads(line)
        for line in (box_path.parent / (prefix + ".initialization.jsonl"))
        .read_text()
        .splitlines()
    ]
    events = [
        json.loads(line)
        for line in (box_path.parent / (prefix + ".events.jsonl"))
        .read_text()
        .splitlines()
    ]
    seconds = np.full(row["processed_frames"], np.nan)
    for item in initialization:
        seconds[item["frame"]] = item["frame_wall_seconds"]
    last_init = initialization[-1]["frame"]
    seconds[last_init] += max(
        0.0,
        row["initial_seconds"]
        - sum((seconds[item["frame"]] for item in initialization)),
    )
    for event in events:
        seconds[event["frame"]] = event["output_interval_seconds"]
    if not np.all(np.isfinite(seconds) & (seconds > 0)):
        raise ValueError("Missing measured frame timings: " + row["sequence"])
    np.savetxt(box_path.with_suffix(".time.txt"), seconds, fmt="%.9f")


def worker(a):
    entries = json.loads(a.worker_manifest.read_text())
    allowed = {"name", "images", "language"}
    if any((set(e) != allowed for e in entries)):
        raise ValueError("Invalid inference-only worker manifest")
    model_identity = model_config(a)
    import torch
    from inference.reader import configure_reader
    from inference.models.fast import create_fast
    from inference.models.slow import create_slow
    from inference.system.async_tracking import Coordinator

    configure_reader(
        "cuda",
        jpeg_batch=a.jpeg_batch,
        optimized=a.io_optimized,
        pipeline=a.pipeline_optimized,
        png_workers=a.png_workers,
    )
    from inference.cpu_scheduling import configure as configure_cpu

    configure_cpu(a.fast_cpu_threads, a.fast_cpu_affinity, a.python_switch_interval)
    if torch.cuda.device_count() != (1 if a.single_gpu else 2):
        raise ValueError("GPU visibility must match selected topology")
    torch.cuda.set_device(0)
    from inference.models.slow_backend.runtime import SlowPlusRuntime

    SlowPlusRuntime.encoder_image_cap = None
    fast = slow = None
    rows = []
    try:
        fast = create_fast(a)
        slow = create_slow(a)
        coordinator = Coordinator(fast, slow)
        coordinator.PARAMETERS = dict(coordinator.PARAMETERS, **policy_overrides(a))
        for i, entry in enumerate(entries):
            runtime_entry = dict(
                sequence=entry["name"],
                language=entry["language"],
                frames=len(entry["images"]),
                original_frames=len(entry["images"]),
            )
            images = [Path(p) for p in entry["images"]]
            if i == 0:
                warmup = coordinator.evaluate_sequence(
                    runtime_entry,
                    a.dataset_root,
                    a.output / "_warmup" / a.worker_manifest.stem,
                    max_frames=min(12, len(images)),
                    warmup=True,
                    frame_paths=images,
                )
                if a.variant == "catchanything":
                    from inference.reader import read_rgb

                    warmup_image = read_rgb(images[0])
                    coordinator.prepare_candidate_graph(warmup_image)
            torch.cuda.reset_peak_memory_stats()
            row = coordinator.evaluate_sequence(
                runtime_entry,
                a.dataset_root,
                a.output / "sequences" / sequence_key(entry["name"]),
                max_frames=a.max_frames,
                frame_paths=images,
            )
            row["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            row["gpu_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            row["single_gpu"] = a.single_gpu
            row["execution_variant"] = model_identity["execution_variant"]
            row["workflow"] = a.variant
            row["model_release"] = model_identity.get("id", a.variant)
            row["backend"] = fast.diagnostics()
            row["preset"] = a.preset
            timing_file(a.output, row)
            rows.append(row)
            atomic_json(a.output / (a.worker_manifest.stem + ".results.json"), rows)
    finally:
        if a.variant == "catchanything":
            from inference.cuda_jpeg_reader import statistics

            atomic_json(
                a.output / (a.worker_manifest.stem + ".decoder.json"),
                dict(
                    policy="rgb-jpeg-cuda_other-jpeg-pillow-v1",
                    cpu_fallback="per-frame Pillow header check: non-RGB or non-JPEG",
                    counts_including_warmup=dict(statistics),
                ),
            )
        if slow is not None:
            slow.close()
        if fast is not None:
            fast.close()


def launch(a, metadata):
    ids = a.gpus.split(",")
    width = 1 if a.single_gpu else 2
    if (
        len(ids) % width
        or not ids
        or len(set(ids)) != len(ids)
        or (not all((i.isdigit() for i in ids)))
    ):
        raise ValueError("--gpus requires unique GPU IDs in fast/slow pairs")
    for marker in ("results.json", "status.json", "sequences"):
        if (a.output / marker).exists():
            raise ValueError(
                "Use a fresh output directory for inference: " + str(a.output)
            )
    identity = model_config(a)
    atomic_json(a.output / "model_identity.json", identity)
    atomic_json(
        a.output / "arguments.json",
        {k: str(v) if isinstance(v, Path) else v for (k, v) in vars(a).items()},
    )
    groups = [ids[i : i + width] for i in range(0, len(ids), width)][
        : len(metadata["entries"])
    ]
    state = dict(status="running", started=time.time(), gpu_groups=groups)
    atomic_json(a.output / "status.json", state)
    jobs = []
    try:
        for index, group in enumerate(groups):
            entries = [
                {key: e[key] for key in ("name", "images", "language")}
                for e in metadata["entries"][index :: len(groups)]
            ]
            manifest = a.output / f"worker{index}.json"
            atomic_json(manifest, entries)
            command = [sys.executable, "-m", "inference.benchmark"]
            command += worker_arguments(a)
            command += ["--worker-manifest", str(manifest)]
            log = (a.output / f"worker{index}.log").open("w")
            proc = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(group)),
            )
            jobs.append((proc, log, manifest))
        codes = [p.wait() for (p, _, _) in jobs]
        if any(codes):
            raise RuntimeError(f"Worker failure codes {codes}; inspect worker*.log")
        rows = []
        for _, _, manifest in jobs:
            rows.extend(
                json.loads((a.output / (manifest.stem + ".results.json")).read_text())
            )
        if len(rows) != len(metadata["entries"]) or {r["sequence"] for r in rows} != {
            e["name"] for e in metadata["entries"]
        }:
            raise ValueError("Missing or duplicated sequence results")
        atomic_json(
            a.output / "results.json", sorted(rows, key=lambda r: r["sequence"])
        )
        state.update(status="complete", finished=time.time(), sequences=len(rows))
    except BaseException as error:
        state.update(status="failed", finished=time.time(), error=repr(error))
        raise
    finally:
        for proc, _, _ in jobs:
            if proc.poll() is None:
                proc.terminate()
        for proc, log, _ in jobs:
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            log.close()
        atomic_json(a.output / "status.json", state)


def main(dataset=None):
    a = parse_args(dataset)
    a.output = a.output.expanduser().resolve()
    a.dataset_root = a.dataset_root.expanduser().resolve()
    if a.max_sequences < 0 or a.max_frames < 0 or a.max_frames == 1:
        raise ValueError(
            "Limits must be nonnegative; frame smoke tests require at least two frames"
        )
    if a.worker_manifest:
        worker(a)
        return
    if a.stage in ("score", "export"):
        meta = json.loads((a.output / "dataset_manifest.json").read_text())
        if meta["dataset"] != a.dataset or meta["split"] != a.split:
            raise ValueError("Dataset/split differs from saved run")
        if a.dataset == "mgit" and meta.get("language") != f"{a.mgit_language}-static":
            raise ValueError(
                "MGIT language protocol differs from saved run; do not relabel Story as Action"
            )
    else:
        meta = catalog(a)
        print(
            json.dumps(
                dict(
                    dataset=a.dataset,
                    split=a.split,
                    sequences=len(meta["entries"]),
                    frames=sum((len(e["images"]) for e in meta["entries"])),
                    full_benchmark=meta["full_benchmark"],
                ),
                indent=2,
            )
        )
        if a.check_only:
            model_config(a)
            return
        if a.stage == "prepare":
            return
        launch(a, meta)
    if a.stage in ("all", "score") and a.dataset != "frames":
        from inference.evaluation.report import evaluate

        report = evaluate(a.output, scoring_protocol=a.scoring_protocol)
        print(
            json.dumps(
                {k: v for (k, v) in report.items() if k != "per_sequence"}, indent=2
            )
        )
    if a.stage in ("all", "score", "infer", "export"):
        from inference.evaluation.result_bundle import export_result

        export_result(a.output)
        if a.stage in ("all", "score") and a.dataset != "frames":
            from inference.report import summarize

            summarize(a.output)
    if a.stage == "export" or (
        a.stage == "all"
        and a.dataset == "mgit"
        and (a.split == "test")
        and meta["full_benchmark"]
    ):
        from inference.evaluation.report import export_mgit

        print(export_mgit(a.output, a.tracker_name))


if __name__ == "__main__":
    main()
