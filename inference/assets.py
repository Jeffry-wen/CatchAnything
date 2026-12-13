"""Portable asset identity checks; paths may move, checkpoint identities may not."""

import json
import os
from pathlib import Path
from .common import ROOT, sha256


def configure(args, *, verify_engines=True, validate_dataset=True):
    for name in (
        "dataset_root",
        "slow_checkpoint",
        "lorat_root",
        "lorat_weight",
        "torch_home",
        "head_checkpoint",
        "fast_checkpoint",
        "fast_weights",
        "slow_weights",
        "fast_engine",
        "qwen_engine",
        "manifest",
        "output",
    ):
        value = getattr(args, name, None)
        if value is not None:
            setattr(args, name, Path(value).expanduser().resolve())
    if not (args.lorat_root / "trackit").is_dir():
        raise FileNotFoundError("Missing pinned LoRAT source: " + str(args.lorat_root))
    if validate_dataset and args.dataset_root.name != "test":
        raise ValueError("Evaluation requires the TNL2K test directory")
    variant = {}
    if getattr(args, "release_manifest", None):
        release = json.loads(Path(args.release_manifest).read_text())
        if release["base_variant"] != args.variant:
            raise ValueError("Experiment release/base variant mismatch")
        fast_assets = [e for e in release.get("assets", []) if e["kind"] == "fast"]
        if (
            len(fast_assets) != 1
            or fast_assets[0]["sha256"] != release["checkpoint_sha256"]
        ):
            raise ValueError(
                "Experiment fast checkpoint must match its pinned asset hash"
            )
        if (
            not release.get("shared")
            or not release.get("assets")
            or not release.get("id")
        ):
            raise ValueError("Incomplete experiment release asset manifest")
        variant = release
    mapping, verified, by_digest = {}, {}, {}
    for entry in variant["shared"] + variant["assets"]:
        kind = entry["kind"]
        path = (
            args.slow_checkpoint / entry["relative"]
            if kind == "slow"
            else args.torch_home / entry["relative"]
            if kind == "torch"
            else args.fast_checkpoint
            if kind == "fast"
            else args.lorat_weight
        )
        actual = sha256(path)
        if actual != entry["sha256"]:
            raise ValueError("Asset differs from the evaluated release: " + str(path))
        mapping[entry["original"]] = str(path)
        verified[str(path)] = actual
        by_digest[actual] = str(path)
    fast_checkpoint = args.fast_checkpoint
    if sha256(fast_checkpoint) != variant["checkpoint_sha256"]:
        raise ValueError(
            "Expected the released "
            + variant["display_name"]
            + " checkpoint: "
            + str(fast_checkpoint)
        )
    verified[str(fast_checkpoint)] = variant["checkpoint_sha256"]
    if verify_engines and args.preset == "full":
        report = json.loads((args.fast_engine.parent / "report.json").read_text())
        if report["checkpoint_sha256"] != variant["checkpoint_sha256"]:
            raise ValueError("Fast engine belongs to another checkpoint/variant")
        if sha256(args.fast_engine) != report["engine_sha256"]:
            raise ValueError("Fast engine differs from its validation report")
        qreport = json.loads(args.qwen_engine.with_suffix(".trt.json").read_text())
        if (
            sha256(args.qwen_engine) != qreport["engine_sha256"]
            or not qreport["finite"]
        ):
            raise ValueError("Qwen engine differs from its finite validation report")
        contract = json.loads(
            args.qwen_engine.with_suffix(".contract.json").read_text()
        )
        if contract["checkpoint_identity_sha256"] != sha256(
            args.slow_checkpoint / "release.json"
        ):
            raise ValueError("Qwen engine belongs to another slow checkpoint")
        if contract.get("merge_order") != "checkpoint_fp32_lora_then_bf16_precast":
            raise ValueError("Qwen engine has the wrong LoRA merge order")
        for metadata in (report, contract):
            for old, digest in metadata.get("asset_sha256", {}).items():
                if digest not in by_digest:
                    raise ValueError(
                        "Engine references an unverified model asset: " + old
                    )
                mapping[old] = by_digest[digest]
    os.environ.update(
        LORAT_ROOT=str(args.lorat_root),
        LORAT_WEIGHT_PATH=str(args.lorat_weight),
        LORAT_VARIANT="B-378" if args.variant == "b" else "L-378",
        TORCH_HOME=str(args.torch_home),
        INFERENCE_RELEASE_ASSET_MAP=json.dumps(mapping),
    )
    return dict(variant, verified_assets=verified)
