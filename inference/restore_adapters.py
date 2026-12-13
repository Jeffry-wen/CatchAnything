from __future__ import annotations
from typing import Dict
from inference.core.processing_tracking_anything import TrackingAnythingProcessor


def _is_distributed_wrapper(model) -> bool:
    qualified_name = f"{type(model).__module__}.{type(model).__name__}".lower()
    markers = (
        "deepspeed",
        "fullyshardeddataparallel",
        "distributeddataparallel",
    )
    return any(marker in qualified_name for marker in markers)


def restore_adapter_schema(
    model,
    processor: TrackingAnythingProcessor,
    *,
    llm_lora_rank: int = 0,
    backbone_lora_rank: int = 0,
    lora_dropout: float = 0.05,
) -> Dict[str, int]:
    """Restore vocabulary and LoRA module names before checkpoint loading.

    This builds the learned checkpoint schema, without any optimizer or loop.
    The model loader freezes all parameters immediately after restoring tensors.
    """

    if _is_distributed_wrapper(model):
        raise RuntimeError(
            "prepare TrackingAnything before DeepSpeed/FSDP/DDP wrapping"
        )
    llm_lora_rank = int(llm_lora_rank)
    backbone_lora_rank = int(backbone_lora_rank)
    if llm_lora_rank < 0 or backbone_lora_rank < 0:
        raise ValueError("LoRA ranks must be non-negative")
    if getattr(model, "use_llm_lora", False) and llm_lora_rank:
        raise RuntimeError("the model already contains an LLM LoRA adapter")
    if hasattr(model.vision_model, "peft_config") and backbone_lora_rank:
        raise RuntimeError("the model already contains a vision LoRA adapter")

    alignment = processor.add_special_tokens(model)

    if backbone_lora_rank:
        model.wrap_backbone_lora(
            r=backbone_lora_rank,
            lora_alpha=2 * backbone_lora_rank,
            lora_dropout=float(lora_dropout),
        )
        model.config.use_backbone_lora = backbone_lora_rank
    if llm_lora_rank:
        model.wrap_llm_lora(
            r=llm_lora_rank,
            lora_alpha=2 * llm_lora_rank,
            lora_dropout=float(lora_dropout),
        )
        model.config.use_llm_lora = llm_lora_rank

    model.config.use_cache = False
    model.config.text_config.use_cache = False
    alignment["llm_lora_rank"] = llm_lora_rank
    alignment["backbone_lora_rank"] = backbone_lora_rank
    return alignment
