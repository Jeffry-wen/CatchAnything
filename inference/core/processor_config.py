"""Resolve inference-time preprocessing and attention from the verified checkpoint."""

import json
from pathlib import Path
from typing import Any, Dict
from .processing_tracking_anything import PROMPT_CONTRACTS


def load_training_config(path: Path) -> Dict[str, Any]:
    """Read the metadata packaged with the Semantic Grounder."""
    config = json.loads(path.read_text(encoding="utf-8"))
    model = config["model"]
    if int(model["memory_num_slots"]) != 6 or int(model["memory_token_count"]) != 48:
        raise ValueError("Expected six memory slots with eight tokens each")
    memory_processor_kwargs(config)
    memory_attention_score_kwargs(config)
    return config


def memory_processor_kwargs(config: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve memory-crop settings and an optional prompt contract.

    Schema-v1 recipes predate an explicit crop contract and retain their
    historical 1.25x/448 behavior. Schema-v2 recipes must declare it.
    """

    # Do not add a keyword for old recipes: their constructor defaults and
    # serialized prompt behavior remain unchanged.
    prompt_kwargs = {}
    if "prompt_contract" in config["data"]:
        contract = config["data"]["prompt_contract"]
        if not isinstance(contract, str) or contract not in PROMPT_CONTRACTS:
            raise ValueError(f"unsupported tracking prompt contract: {contract!r}")
        prompt_kwargs["prompt_contract"] = contract
    crop = config["data"].get("memory_crop")
    if crop is None:
        if int(config.get("schema_version", 1)) >= 2:
            raise ValueError("schema-v2 training must declare memory_crop")
        return {"crop_size": 448, "crop_scale": 1.25, **prompt_kwargs}
    if crop.get("shape") != "square":
        raise ValueError("memory crop must be square")
    if crop.get("padding") != "edge":
        raise ValueError("memory crop padding must be edge")
    if crop.get("resize") != "bicubic":
        raise ValueError("memory crop resize must be bicubic")
    crop_size = int(crop["output_size"])
    crop_scale = float(crop["scale"])
    if crop_size <= 0:
        raise ValueError("memory crop output_size must be positive")
    if crop_scale < 1.0:
        raise ValueError("memory crop scale must be at least 1")
    model = config["model"]
    return {
        "crop_size": crop_size,
        "crop_scale": crop_scale,
        "memory_token_count": int(model["memory_token_count"]),
        "memory_num_slots": int(model["memory_num_slots"]),
        **prompt_kwargs,
    }


def memory_attention_score_kwargs(config: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve the scalar supplied to memory attention for every slot."""

    score = config["data"].get("memory_attention_score", {})
    source = str(score.get("source", "memory_score"))
    if source not in ("memory_score", "confidence"):
        raise ValueError(
            "memory attention score source must be 'memory_score' or 'confidence'"
        )
    anchor_score = float(score.get("anchor_score", 1.0))
    if not 0.0 < anchor_score <= 1.0:
        raise ValueError("memory anchor attention score must be in (0, 1]")
    return {
        "memory_score_source": source,
        "memory_anchor_score": anchor_score,
    }
