from __future__ import annotations
import re
from pathlib import Path
from typing import *
import numpy as np
import torch
from transformers import AutoProcessor
from .modeling_tracking_anything import TrackingAnythingForConditionalGeneration
from .processing_tracking_anything import TrackingAnythingProcessor
from .processor_config import load_training_config, memory_processor_kwargs
from inference.restore_schema import restore_parameter_schema
from inference.restore_adapters import restore_adapter_schema

FORWARD_KEYS = frozenset(
    (
        "pixel_values",
        "input_ids",
        "attention_mask",
        "position_ids",
        "image_grid_hws",
        "memory_pixel_values",
        "memory_grid_hws",
        "memory_batch_slot",
        "memory_region_coverage",
        "memory_relative_frame_gaps",
        "memory_scores",
        "memory_slot_valid_mask",
        "memory_token_mask",
        "language_token_mask",
        "track_query_mask",
    )
)


GENERATION_KEYS = frozenset(
    (
        "pixel_values",
        "input_ids",
        "attention_mask",
        "image_grid_hws",
        "memory_pixel_values",
        "memory_grid_hws",
        "memory_batch_slot",
        "memory_region_coverage",
        "memory_relative_frame_gaps",
        "memory_scores",
        "memory_slot_valid_mask",
        "memory_token_mask",
        "language_token_mask",
    )
)


def _load_model(
    *,
    config: Mapping[str, object],
    checkpoint_path: Path,
    device: torch.device,
) -> Tuple[
    TrackingAnythingForConditionalGeneration,
    TrackingAnythingProcessor,
    Mapping[str, object],
]:
    if not checkpoint_path.is_dir():
        raise ValueError("Expected the verified Semantic Grounder directory")
    from .model_release import load_release_config

    released_config = load_release_config(checkpoint_path)
    released_config["vision_attention_backend"] = config.get(
        "vision_attention_backend", released_config["vision_attention_backend"]
    )
    config = released_config
    base_path = Path(str(config["checkpoint"]))
    base_processor = AutoProcessor.from_pretrained(
        base_path,
        trust_remote_code=True,
        use_fast=True,
    )
    recipe = load_training_config(Path(str(config["training_recipe"])))
    processor_kwargs = memory_processor_kwargs(recipe)
    processor = TrackingAnythingProcessor(base_processor, **processor_kwargs)
    from .checkpoint_metadata import model_configuration

    model_config = TrackingAnythingForConditionalGeneration.config_class.from_dict(
        model_configuration(base_path)
    )
    model_config.vision_attention_backend = str(config["vision_attention_backend"])
    model_config.memory_crop_size = int(processor_kwargs["crop_size"])
    model_config.memory_crop_scale = float(processor_kwargs["crop_scale"])
    model = TrackingAnythingForConditionalGeneration.from_pretrained(
        base_path,
        config=model_config,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    alignment = restore_adapter_schema(
        model,
        processor,
        llm_lora_rank=int(config.get("llm_lora_rank", 0)),
        backbone_lora_rank=0,
        lora_dropout=float(config.get("lora_dropout", 0.05)),
    )
    # Match the training-time module dtypes and parameter names exactly before
    # restoring the trainable-only Stage-2 checkpoint.
    _, trainable_counts = restore_parameter_schema(model, config)
    from .model_release import load_release_payload

    payload = load_release_payload(checkpoint_path)
    expected_format = f"tracking_anything_{str(config.get('stage', 'stage2'))}"
    if payload.get("format") != expected_format:
        raise RuntimeError(
            "checkpoint/config stage mismatch: expected "
            f"{expected_format!r}, got {payload.get('format')!r}"
        )
    saved = payload.get("trainable_state_dict")
    if not isinstance(saved, dict):
        raise RuntimeError("checkpoint has no trainable_state_dict")
    current = dict(model.named_parameters())
    expected_saved = {
        name for name, parameter in current.items() if parameter.requires_grad
    }
    if set(saved) != expected_saved:
        raise RuntimeError(
            "release trainable tensor names do not match the model contract"
        )
    missing = sorted(set(saved) - set(current))
    if missing:
        raise RuntimeError(
            f"checkpoint parameters are absent from model: {missing[:5]}"
        )
    with torch.no_grad():
        for name, value in saved.items():
            parameter = current[name]
            if tuple(parameter.shape) != tuple(value.shape):
                raise RuntimeError(
                    f"shape mismatch for {name}: "
                    f"{tuple(value.shape)} != {tuple(parameter.shape)}"
                )
            if parameter.dtype != value.dtype:
                raise RuntimeError(
                    f"release tensor dtype mismatch for {name}: "
                    f"{value.dtype} != {parameter.dtype}; refusing lossy restore"
                )
            parameter.copy_(value.to(dtype=parameter.dtype))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.to(device)
    model.eval()
    return (
        model,
        processor,
        {
            "format": str(payload["format"]),
            "step": int(payload["step"]),
            "alignment": dict(alignment),
            "trainable_parameter_counts": dict(trainable_counts),
            "restored_parameter_tensors": len(saved),
        },
    )


def _move_batch(batch: Mapping[str, object], device: torch.device) -> Dict[str, object]:
    return {
        key: (
            value.to(device=device, non_blocking=True)
            if torch.is_tensor(value)
            else value
        )
        for key, value in batch.items()
    }


def _parse_ar_box(text: str) -> Tuple[str, Optional[np.ndarray], str]:
    """Return status, normalized xyxy (if valid), and a short diagnostic."""

    spans = re.findall(r"<box>(.*?)</box>", text, flags=re.DOTALL)
    if len(spans) != 1:
        return "parse_failure", None, f"box_span_count={len(spans)}"
    compact = re.sub(r"\s+", "", spans[0])
    if compact == "none":
        return "valid_none", None, "native_negative"
    tokens = re.findall(r"<([0-9]{1,4})>", compact)
    reconstructed = "".join(f"<{value}>" for value in tokens)
    if reconstructed != compact or len(tokens) != 4:
        return "parse_failure", None, "expected_four_coordinate_tokens"
    coordinates = np.asarray([int(value) for value in tokens], dtype=np.int64)
    if np.any(coordinates < 0) or np.any(coordinates > 1000):
        return "invalid_geometry", None, "coordinate_out_of_range"
    if coordinates[2] <= coordinates[0] or coordinates[3] <= coordinates[1]:
        return "invalid_geometry", None, "degenerate_or_inverted_xyxy"
    return "valid_box", coordinates.astype(np.float64) / 1000.0, "ok"
