"""Portable, pickle-free inference bundles with exact unmerged LoRA weights."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

RELEASE_FORMAT = "tracking_anything_inference_bundle_v1"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def bundle_path(root: Path, name: str) -> Path:
    """Reject absolute paths, traversal and escaping symlinks in manifests."""
    root = Path(root).resolve()
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError("release paths must be relative and stay inside the bundle")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("release symlink escapes the bundle")
    return path


def read_release(root: Path) -> dict:
    root = Path(root).resolve()
    manifest = json.loads((root / "release.json").read_text())
    if manifest.get("format") != RELEASE_FORMAT:
        raise ValueError("unsupported TrackingAnything inference bundle")
    if manifest.get("checkpoint_format") != "tracking_anything_stage2":
        raise ValueError("release is not a Stage2 checkpoint")
    for key in ("base", "weights", "inference_config", "training_recipe"):
        bundle_path(root, manifest[key])
    return manifest


def load_release_config(root: Path) -> dict:
    """Resolve a relocatable bundle into the existing evaluator's config."""
    root = Path(root).resolve()
    manifest = read_release(root)
    config = json.loads(bundle_path(root, manifest["inference_config"]).read_text())
    # Only the checkpoint adapter needs to know the serialized score key.
    for field in list(config):
        if field.startswith("fixed_v") and field.endswith("_score_lambda"):
            config["fixed_score_lambda"] = config.pop(field)
    config["checkpoint"] = str(bundle_path(root, manifest["base"]))
    config["training_recipe"] = str(bundle_path(root, manifest["training_recipe"]))
    return config


def load_release_payload(root: Path) -> dict:
    """Read tensor-only weights, never a downloaded Python pickle."""
    from safetensors.torch import load_file

    root = Path(root).resolve()
    manifest = read_release(root)
    state = load_file(str(bundle_path(root, manifest["weights"])), device="cpu")
    if len(state) != manifest["trainable_tensor_count"]:
        raise ValueError("release tensor count mismatch")
    if sum(t.numel() for t in state.values()) != manifest["trainable_parameter_count"]:
        raise ValueError("release parameter count mismatch")
    return {
        "format": manifest["checkpoint_format"],
        "step": manifest["step"],
        "config": load_release_config(root),
        "trainable_state_dict": state,
    }


def verify_release(root: Path) -> dict:
    """Hash every published file. Run once after downloading a pinned revision."""
    root = Path(root).resolve()
    manifest = read_release(root)
    count = 0
    for name, info in manifest["files"].items():
        path = bundle_path(root, name)
        if path.stat().st_size != info["size"] or digest(path) != info["sha256"]:
            raise ValueError(f"release checksum mismatch: {name}")
        count += 1
    payload = load_release_payload(root)
    return {
        "status": "PASS",
        "files": count,
        "step": payload["step"],
        "tensors": len(payload["trainable_state_dict"]),
    }


def load_released_model(root: Path, *, device="cpu", vision_attention_backend="auto"):
    """Return (model, processor, metadata); requires the public runtime source.

    The full base is bundled, so no private asset repository is needed. The
    processor's bundled Python code is trusted in the same way as the source
    checkout. This is intentionally not a vanilla AutoModel.from_pretrained.
    """
    import torch
    from .grounder_loading import _load_model

    config = load_release_config(root)
    config["vision_attention_backend"] = vision_attention_backend
    return _load_model(
        config=config, checkpoint_path=Path(root), device=torch.device(device)
    )
