from __future__ import annotations
import math
from typing import *
import torch
from torch import nn
from inference.core.modeling_tracking_anything import (
    TrackingAnythingForConditionalGeneration,
)


def _count(parameters: Iterable[nn.Parameter]) -> int:
    return sum(parameter.numel() for parameter in parameters)


def restore_parameter_schema(
    model: TrackingAnythingForConditionalGeneration,
    config: Mapping[str, object],
) -> Tuple[List[Dict[str, object]], Dict[str, int]]:
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    train_modules = config["train_modules"]
    optimizer_config = config["optimizer"]
    learning_rates = {
        "memory_encoder": float(optimizer_config["memory_encoder_lr"]),
        "bbox_presence_head": float(optimizer_config["bbox_presence_head_lr"]),
        "track_query_residual": float(optimizer_config["track_query_residual_lr"]),
        "llm_lora": float(optimizer_config.get("llm_lora_lr", 0.0)),
        "vision_projection_mlp": float(
            optimizer_config.get("vision_projection_mlp_lr", 0.0)
        ),
        "heatmap_decoder": float(optimizer_config.get("heatmap_decoder_lr", 0.0)),
    }
    grouped_parameters: Dict[str, List[nn.Parameter]] = {}
    expected_trainable = set()
    fixed_score_parameter_names = set()

    fixed_score_lambda = config.get("fixed_score_lambda")
    if fixed_score_lambda is not None:
        mixer = model.memory_encoder.current_to_memory_mixer
        if not hasattr(mixer, "temporal_attention"):
            raise RuntimeError(
                "fixed attention score lambda requires temporal attention"
            )
        attentions = [mixer.temporal_attention]
        attentions.extend(list(getattr(mixer, "additional_temporal_attentions", ())))
        attention = attentions[0]
        fixed_value = float(fixed_score_lambda)
        if fixed_value <= 0.0 or fixed_value > float(attention.max_score_lambda):
            raise ValueError("fixed attention score lambda is outside model bounds")
        raw_value = math.log(math.expm1(fixed_value))
        with torch.no_grad():
            for layer_index, layer_attention in enumerate(attentions):
                if fixed_value > float(layer_attention.max_score_lambda):
                    raise ValueError(
                        "fixed attention score lambda is outside temporal "
                        f"layer-{layer_index + 1} bounds"
                    )
                layer_attention.raw_score_lambda.fill_(raw_value)
        fixed_score_parameter_names.add(
            "memory_encoder.current_to_memory_mixer.temporal_attention.raw_score_lambda"
        )
        fixed_score_parameter_names.update(
            "memory_encoder.current_to_memory_mixer."
            f"additional_temporal_attentions.{index}.raw_score_lambda"
            for index in range(len(attentions) - 1)
        )

    def add(name: str, named_parameters) -> None:
        parameters = []
        for parameter_name, parameter in named_parameters:
            if parameter_name in fixed_score_parameter_names:
                continue
            if parameter_name in expected_trainable:
                continue
            parameter.requires_grad_(True)
            parameters.append(parameter)
            expected_trainable.add(parameter_name)
        if not parameters:
            raise RuntimeError(f"requested trainable group {name} is empty")
        grouped_parameters[name] = parameters

    # Keep fp32 master parameters for the newly trained modules while the
    # frozen 3B backbone remains bf16.
    if train_modules["memory_encoder"]:
        model.memory_encoder.float()
        add(
            "memory_encoder",
            model.memory_encoder.named_parameters(prefix="memory_encoder"),
        )
    if train_modules["bbox_presence_head"]:
        model.bbox_head.float()
        bbox_named_parameters = model.bbox_head.named_parameters(prefix="bbox_head")
        if float(config["loss"]["presence_weight"]) == 0.0:
            bbox_named_parameters = (
                (name, parameter)
                for name, parameter in bbox_named_parameters
                if not name.startswith("bbox_head.presence.")
            )
        add(
            "bbox_presence_head",
            bbox_named_parameters,
        )
    if train_modules["track_query_residual"]:
        model.track_query_residual.data = model.track_query_residual.data.float()
        add(
            "track_query_residual",
            [("track_query_residual", model.track_query_residual)],
        )
    if train_modules.get("heatmap_decoder", False):
        if model.heatmap_decoder is None:
            raise RuntimeError("heatmap training requested but decoder is disabled")
        model.heatmap_decoder.float()
        add(
            "heatmap_decoder",
            model.heatmap_decoder.named_parameters(prefix="heatmap_decoder"),
        )
    if train_modules["llm_lora"]:
        add(
            "llm_lora",
            (
                (name, parameter)
                for name, parameter in model.named_parameters()
                if "lora_" in name
            ),
        )
    if train_modules["vision_projection_mlp"]:
        model.mlp1.float()
        add(
            "vision_projection_mlp",
            model.mlp1.named_parameters(prefix="mlp1"),
        )

    groups = []
    counts = {}
    for group_name, parameters in grouped_parameters.items():
        learning_rate = learning_rates[group_name]
        if learning_rate <= 0:
            raise ValueError(f"{group_name} learning rate must be positive")
        groups.append(
            {
                "params": parameters,
                "lr": learning_rate,
                "initial_lr": learning_rate,
                "weight_decay": (
                    0.0
                    if group_name == "track_query_residual"
                    else float(optimizer_config["weight_decay"])
                ),
                "group_name": group_name,
            }
        )
        counts[group_name] = _count(parameters)
    counts["total"] = sum(counts.values())
    all_trainable = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    if all_trainable != expected_trainable:
        extra = sorted(all_trainable - expected_trainable)
        missing = sorted(expected_trainable - all_trainable)
        raise RuntimeError(
            f"trainable parameter mismatch: extra={extra[:5]}, missing={missing[:5]}"
        )
    if model.get_input_embeddings().weight.requires_grad:
        raise RuntimeError("the tied token embedding must remain frozen")
    if fixed_score_lambda is not None:
        mixer = model.memory_encoder.current_to_memory_mixer
        attentions = [mixer.temporal_attention]
        attentions.extend(list(getattr(mixer, "additional_temporal_attentions", ())))
        for layer_index, attention in enumerate(attentions):
            effective = attention.score_lambda
            expected = torch.full_like(effective, float(fixed_score_lambda))
            if not torch.allclose(effective, expected, atol=1e-6, rtol=0.0):
                raise RuntimeError(
                    "effective attention score lambda differs from its fixed "
                    f"contract at temporal layer {layer_index + 1}"
                )
            if attention.raw_score_lambda.requires_grad:
                raise RuntimeError(
                    "fixed attention score lambda must not be trainable at "
                    f"temporal layer {layer_index + 1}"
                )
    return groups, counts
