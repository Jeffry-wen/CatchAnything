"""Configuration for TrackingAnything."""

from __future__ import annotations

import copy
from typing import Any, Dict, Sequence

from eaglevl.model.locany.configuration_locateanything import LocateAnythingConfig


class TrackingAnythingConfig(LocateAnythingConfig):
    model_type = "tracking_anything"

    def __init__(
        self,
        memory_num_slots: int = 6,
        memory_tokens_per_slot: int = 8,
        memory_resampler_num_queries: int | None = None,
        memory_crop_size: int = 448,
        memory_crop_scale: float = 1.25,
        memory_num_time_buckets: int = 8,
        memory_resampler_layers: int = 2,
        memory_num_heads: int = 16,
        memory_ffn_dim: int = 8192,
        memory_dropout: float = 0.1,
        memory_mixer_version: str = "temporal",
        memory_current_num_queries: int = 8,
        memory_language_gate_init: float = 0.1,
        memory_current_static_score_lambda_init: float = 0.1,
        memory_current_dynamic_relevance_lambda_init: float = 1.0,
        memory_cross_cross_ffn_dim: int = 4096,
        memory_cross_cross_residual_gate_init: float = 0.1,
        memory_cross_score_lambda_init: float = 0.1,
        memory_residual_current_residual_gate_init: float = 0.05,
        memory_residual_score_lambda_init: float = 0.1,
        memory_residual_score_lambda_max: float = 1.0,
        memory_readout_readout_ffn_dim: int = 4096,
        memory_readout_score_lambda_init: float = 0.1,
        memory_readout_score_lambda_max: float = 1.0,
        memory_temporal_score_std_floor: float = 0.08,
        memory_temporal_score_clip: float = 2.0,
        memory_temporal_front_residual_gate: float = 0.1,
        memory_temporal_additive_score_residual_scale: float = 0.05,
        memory_temporal_temporal_layers: int = 1,
        memory_temporal_late_bridge_residual_gate_init: float = 0.1,
        memory_temporal_late_bridge_residual_gate_max: float = 1.0,
        memory_temporal_late_bridge_max_score_prior_ratio: float = 3.0,
        memory_patch_patch_gate_hidden_dim: int = 256,
        memory_patch_patch_gate_init: float = 0.8,
        memory_patch_patch_fusion_mode: str = "convex",
        memory_region_region_bias_clip: float = 4.0,
        memory_region_region_bias_scale: float = 1.0,
        memory_region_gate_projection_dim: int = 256,
        memory_region_gate_hidden_dim: int = 256,
        memory_region_gate_structural_embedding_dim: int = 32,
        memory_region_gate_temperature: float = 0.07,
        memory_region_gate_score_transition_fraction: float = 0.1,
        llm_memory_score_bias_enabled: bool = False,
        llm_memory_score_bias_layers: Sequence[int] = (),
        llm_memory_score_bias_per_layer_prior_ratio: float = 3.0,
        llm_memory_score_bias_query_scope: str = "after_memory_end",
        llm_memory_score_bias_layer_allocation: str = "fixed_per_layer",
        vision_attention_backend: str = "auto",
        memory_start_token_id: int | None = None,
        memory_context_token_id: int | None = None,
        memory_end_token_id: int | None = None,
        track_query_token_id: int | None = None,
        box_start_token_id: int | None = None,
        none_token_id: int | None = None,
        coordinate_token_start_id: int | None = None,
        coordinate_token_end_id: int | None = None,
        ar_loss_reduction: str = "per_sample",
        token_loss_weight: float = 1.0,
        mtp_loss_weight: float = 0.0,
        mtp_mask_token_id: int | None = None,
        mtp_null_token_id: int | None = None,
        mtp_box_end_token_id: int | None = None,
        mtp_eos_token_id: int | None = None,
        bbox_l1_loss_weight: float = 2.0,
        bbox_giou_loss_weight: float = 2.0,
        presence_loss_weight: float = 0.5,
        presence_negative_sample_weight: float = 1.0,
        gate_loss_weight: float = 0.0,
        memory_reject_loss_weight: float = 0.0,
        memory_reject_margin: float = 0.5,
        heatmap_enabled: bool = False,
        heatmap_hidden_dim: int = 256,
        heatmap_loss_weight: float = 0.0,
        heatmap_sigma_divisor: float = 6.0,
        heatmap_min_sigma_cells: float = 0.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if memory_num_slots not in (5, 6):
            raise ValueError("TrackingAnything supports M1-M5 or M1-M6")
        if memory_tokens_per_slot <= 0:
            raise ValueError("memory_tokens_per_slot must be positive")
        self.memory_num_slots = int(memory_num_slots)
        self.memory_tokens_per_slot = int(memory_tokens_per_slot)
        self.memory_crop_size = int(memory_crop_size)
        self.memory_crop_scale = float(memory_crop_scale)
        self.memory_num_time_buckets = int(memory_num_time_buckets)
        self.memory_resampler_layers = int(memory_resampler_layers)
        self.memory_num_heads = int(memory_num_heads)
        self.memory_ffn_dim = int(memory_ffn_dim)
        self.memory_dropout = float(memory_dropout)
        if memory_mixer_version not in (
            "temporal",
            "current_attention",
            "token_fusion",
            "residual_fusion",
            "direct_readout",
            "confidence_biased_temporal",
            "dynamic_gate",
            "patch_fusion",
            "extended_readout",
        ):
            raise ValueError("unsupported memory_mixer_version")
        if memory_resampler_num_queries is None:
            memory_resampler_num_queries = memory_tokens_per_slot
        if memory_resampler_num_queries <= 0:
            raise ValueError("memory_resampler_num_queries must be positive")
        self.memory_resampler_num_queries = int(memory_resampler_num_queries)
        if memory_current_num_queries <= 0:
            raise ValueError("memory_current_num_queries must be positive")
        if not 0.0 < memory_language_gate_init < 1.0:
            raise ValueError(
                "memory_language_gate_init must be strictly between zero and one"
            )
        if memory_current_static_score_lambda_init <= 0.0:
            raise ValueError("memory_current_static_score_lambda_init must be positive")
        if memory_current_dynamic_relevance_lambda_init <= 0.0:
            raise ValueError(
                "memory_current_dynamic_relevance_lambda_init must be positive"
            )
        if memory_cross_cross_ffn_dim <= 0:
            raise ValueError("memory_cross_cross_ffn_dim must be positive")
        if not 0.0 < memory_cross_cross_residual_gate_init < 1.0:
            raise ValueError(
                "memory_cross_cross_residual_gate_init must be strictly "
                "between zero and one"
            )
        if memory_cross_score_lambda_init <= 0.0:
            raise ValueError("memory_cross_score_lambda_init must be positive")
        if not 0.0 < memory_residual_current_residual_gate_init < 1.0:
            raise ValueError(
                "memory_residual_current_residual_gate_init must be strictly "
                "between zero and one"
            )
        if memory_residual_score_lambda_max <= 0.0:
            raise ValueError("memory_residual_score_lambda_max must be positive")
        if (
            not 0.0
            < memory_residual_score_lambda_init
            <= memory_residual_score_lambda_max
        ):
            raise ValueError(
                "memory_residual_score_lambda_init must be positive and no larger "
                "than memory_residual_score_lambda_max"
            )
        if memory_readout_readout_ffn_dim <= 0:
            raise ValueError("memory_readout_readout_ffn_dim must be positive")
        if memory_readout_score_lambda_max <= 0.0:
            raise ValueError("memory_readout_score_lambda_max must be positive")
        if (
            not 0.0
            < memory_readout_score_lambda_init
            <= memory_readout_score_lambda_max
        ):
            raise ValueError(
                "memory_readout_score_lambda_init must be positive and no larger "
                "than memory_readout_score_lambda_max"
            )
        if memory_temporal_score_std_floor <= 0.0:
            raise ValueError("memory_temporal_score_std_floor must be positive")
        if memory_temporal_score_clip <= 0.0:
            raise ValueError("memory_temporal_score_clip must be positive")
        if not 0.0 <= memory_temporal_front_residual_gate <= 0.5:
            raise ValueError("memory_temporal_front_residual_gate must be in [0, 0.5]")
        if not 0.0 <= memory_temporal_additive_score_residual_scale <= 0.3:
            raise ValueError(
                "memory_temporal_additive_score_residual_scale must be in [0, 0.3]"
            )
        if int(memory_temporal_temporal_layers) not in (1, 2):
            raise ValueError("memory_temporal_temporal_layers must be 1 or 2")
        if not 0.0 < memory_temporal_late_bridge_residual_gate_max <= 1.0:
            raise ValueError(
                "memory_temporal_late_bridge_residual_gate_max must be in (0, 1]"
            )
        if (
            not 0.0
            < memory_temporal_late_bridge_residual_gate_init
            < memory_temporal_late_bridge_residual_gate_max
        ):
            raise ValueError(
                "memory_temporal_late_bridge_residual_gate_init must be strictly "
                "between zero and memory_temporal_late_bridge_residual_gate_max"
            )
        if memory_temporal_late_bridge_max_score_prior_ratio <= 1.0:
            raise ValueError(
                "memory_temporal_late_bridge_max_score_prior_ratio must exceed one"
            )
        if memory_patch_patch_gate_hidden_dim <= 0:
            raise ValueError("memory_patch_patch_gate_hidden_dim must be positive")
        if not 0.0 < memory_patch_patch_gate_init < 1.0:
            raise ValueError("memory_patch_patch_gate_init must be in (0, 1)")
        if memory_patch_patch_fusion_mode not in ("convex", "residual"):
            raise ValueError(
                "memory_patch_patch_fusion_mode must be convex or residual"
            )
        if memory_region_region_bias_clip <= 0.0:
            raise ValueError("memory_region_region_bias_clip must be positive")
        if memory_region_region_bias_scale <= 0.0:
            raise ValueError("memory_region_region_bias_scale must be positive")
        if memory_region_gate_projection_dim <= 0:
            raise ValueError("memory_region_gate_projection_dim must be positive")
        if memory_region_gate_hidden_dim <= 0:
            raise ValueError("memory_region_gate_hidden_dim must be positive")
        if memory_region_gate_structural_embedding_dim <= 0:
            raise ValueError(
                "memory_region_gate_structural_embedding_dim must be positive"
            )
        if memory_region_gate_temperature <= 0.0:
            raise ValueError("memory_region_gate_temperature must be positive")
        if not 0.0 < memory_region_gate_score_transition_fraction <= 1.0:
            raise ValueError(
                "memory_region_gate_score_transition_fraction must be in (0,1]"
            )
        llm_bias_layers = tuple(int(index) for index in llm_memory_score_bias_layers)
        if bool(llm_memory_score_bias_enabled):
            if not llm_bias_layers:
                raise ValueError(
                    "enabled LLM memory score bias requires selected layers"
                )
            if tuple(sorted(set(llm_bias_layers))) != llm_bias_layers:
                raise ValueError(
                    "LLM memory score bias layers must be sorted and unique"
                )
            num_hidden_layers = int(self.text_config.num_hidden_layers)
            if llm_bias_layers[0] < 0 or llm_bias_layers[-1] >= num_hidden_layers:
                raise ValueError("LLM memory score bias layer index is out of range")
            if llm_memory_score_bias_per_layer_prior_ratio <= 1.0:
                raise ValueError(
                    "LLM memory score bias per-layer ratio must exceed one"
                )
            if llm_memory_score_bias_query_scope != "after_memory_end":
                raise ValueError(
                    "Decoder bias supports only after_memory_end query scope"
                )
            if llm_memory_score_bias_layer_allocation != "fixed_per_layer":
                raise ValueError("Decoder bias supports only fixed_per_layer bias")
        self.memory_mixer_version = str(memory_mixer_version)
        self.memory_current_num_queries = int(memory_current_num_queries)
        self.memory_language_gate_init = float(memory_language_gate_init)
        self.memory_current_static_score_lambda_init = float(
            memory_current_static_score_lambda_init
        )
        self.memory_current_dynamic_relevance_lambda_init = float(
            memory_current_dynamic_relevance_lambda_init
        )
        self.memory_cross_cross_ffn_dim = int(memory_cross_cross_ffn_dim)
        self.memory_cross_cross_residual_gate_init = float(
            memory_cross_cross_residual_gate_init
        )
        self.memory_cross_score_lambda_init = float(memory_cross_score_lambda_init)
        self.memory_residual_current_residual_gate_init = float(
            memory_residual_current_residual_gate_init
        )
        self.memory_residual_score_lambda_init = float(
            memory_residual_score_lambda_init
        )
        self.memory_residual_score_lambda_max = float(memory_residual_score_lambda_max)
        self.memory_readout_readout_ffn_dim = int(memory_readout_readout_ffn_dim)
        self.memory_readout_score_lambda_init = float(memory_readout_score_lambda_init)
        self.memory_readout_score_lambda_max = float(memory_readout_score_lambda_max)
        self.memory_temporal_score_std_floor = float(memory_temporal_score_std_floor)
        self.memory_temporal_score_clip = float(memory_temporal_score_clip)
        self.memory_temporal_front_residual_gate = float(
            memory_temporal_front_residual_gate
        )
        self.memory_temporal_additive_score_residual_scale = float(
            memory_temporal_additive_score_residual_scale
        )
        self.memory_temporal_temporal_layers = int(memory_temporal_temporal_layers)
        self.memory_temporal_late_bridge_residual_gate_init = float(
            memory_temporal_late_bridge_residual_gate_init
        )
        self.memory_temporal_late_bridge_residual_gate_max = float(
            memory_temporal_late_bridge_residual_gate_max
        )
        self.memory_temporal_late_bridge_max_score_prior_ratio = float(
            memory_temporal_late_bridge_max_score_prior_ratio
        )
        self.memory_patch_patch_gate_hidden_dim = int(
            memory_patch_patch_gate_hidden_dim
        )
        self.memory_patch_patch_gate_init = float(memory_patch_patch_gate_init)
        self.memory_patch_patch_fusion_mode = str(memory_patch_patch_fusion_mode)
        self.memory_region_region_bias_clip = float(memory_region_region_bias_clip)
        self.memory_region_region_bias_scale = float(memory_region_region_bias_scale)
        self.memory_region_gate_projection_dim = int(memory_region_gate_projection_dim)
        self.memory_region_gate_hidden_dim = int(memory_region_gate_hidden_dim)
        self.memory_region_gate_structural_embedding_dim = int(
            memory_region_gate_structural_embedding_dim
        )
        self.memory_region_gate_temperature = float(memory_region_gate_temperature)
        self.memory_region_gate_score_transition_fraction = float(
            memory_region_gate_score_transition_fraction
        )
        self.llm_memory_score_bias_enabled = bool(llm_memory_score_bias_enabled)
        self.llm_memory_score_bias_layers = list(llm_bias_layers)
        self.llm_memory_score_bias_per_layer_prior_ratio = float(
            llm_memory_score_bias_per_layer_prior_ratio
        )
        self.llm_memory_score_bias_query_scope = str(llm_memory_score_bias_query_scope)
        self.llm_memory_score_bias_layer_allocation = str(
            llm_memory_score_bias_layer_allocation
        )
        if vision_attention_backend not in (
            "auto",
            "flash_attention_2",
            "sdpa",
            "eager",
        ):
            raise ValueError("unsupported vision_attention_backend")
        self.vision_attention_backend = vision_attention_backend
        self.memory_start_token_id = memory_start_token_id
        self.memory_context_token_id = memory_context_token_id
        self.memory_end_token_id = memory_end_token_id
        self.track_query_token_id = track_query_token_id
        self.box_start_token_id = box_start_token_id
        self.none_token_id = none_token_id
        self.coordinate_token_start_id = coordinate_token_start_id
        self.coordinate_token_end_id = coordinate_token_end_id
        if ar_loss_reduction != "per_sample":
            raise ValueError("TrackingAnything AR loss must use per-sample reduction")
        self.ar_loss_reduction = ar_loss_reduction
        self.token_loss_weight = float(token_loss_weight)
        if mtp_loss_weight < 0:
            raise ValueError("mtp_loss_weight must be nonnegative")
        self.mtp_loss_weight = float(mtp_loss_weight)
        self.mtp_mask_token_id = mtp_mask_token_id
        self.mtp_null_token_id = mtp_null_token_id
        self.mtp_box_end_token_id = mtp_box_end_token_id
        self.mtp_eos_token_id = mtp_eos_token_id
        self.bbox_l1_loss_weight = float(bbox_l1_loss_weight)
        self.bbox_giou_loss_weight = float(bbox_giou_loss_weight)
        self.presence_loss_weight = float(presence_loss_weight)
        if gate_loss_weight < 0.0:
            raise ValueError("gate_loss_weight must be non-negative")
        if self.memory_mixer_version == "dynamic_gate":
            if gate_loss_weight <= 0.0:
                raise ValueError("Dynamic gating requires a positive gate_loss_weight")
        elif gate_loss_weight != 0.0:
            raise ValueError("gate_loss_weight is supported only by Dynamic gating")
        self.gate_loss_weight = float(gate_loss_weight)
        if memory_reject_loss_weight < 0.0:
            raise ValueError("memory_reject_loss_weight must be non-negative")
        if memory_reject_margin <= 0.0:
            raise ValueError("memory_reject_margin must be positive")
        self.memory_reject_loss_weight = float(memory_reject_loss_weight)
        self.memory_reject_margin = float(memory_reject_margin)
        if heatmap_hidden_dim <= 0 or int(heatmap_hidden_dim) % 4:
            raise ValueError("heatmap_hidden_dim must be positive and divisible by 4")
        if heatmap_loss_weight < 0.0:
            raise ValueError("heatmap_loss_weight must be non-negative")
        if bool(heatmap_enabled) != (float(heatmap_loss_weight) > 0.0):
            raise ValueError(
                "heatmap_enabled and a positive heatmap_loss_weight must agree"
            )
        if heatmap_sigma_divisor <= 0.0:
            raise ValueError("heatmap_sigma_divisor must be positive")
        if heatmap_min_sigma_cells <= 0.0:
            raise ValueError("heatmap_min_sigma_cells must be positive")
        self.heatmap_enabled = bool(heatmap_enabled)
        self.heatmap_hidden_dim = int(heatmap_hidden_dim)
        self.heatmap_loss_weight = float(heatmap_loss_weight)
        self.heatmap_sigma_divisor = float(heatmap_sigma_divisor)
        self.heatmap_min_sigma_cells = float(heatmap_min_sigma_cells)
        if presence_negative_sample_weight <= 0:
            raise ValueError("presence_negative_sample_weight must be positive")
        self.presence_negative_sample_weight = float(presence_negative_sample_weight)

        # LocateAnything's custom Qwen currently rebuilds and discards a normal
        # padding mask.  TrackingAnything injects a 4-D key mask into this path.
        # Magi plans cannot represent arbitrary empty-slot holes yet.
        self.text_config._attn_implementation = "sdpa"
        self._attn_implementation = "sdpa"
        self._attn_implementation_internal = "sdpa"

    @property
    def memory_token_count(self) -> int:
        return self.memory_num_slots * self.memory_tokens_per_slot

    @classmethod
    def from_locateanything_config(
        cls,
        base_config: LocateAnythingConfig,
        **overrides: Any,
    ) -> "TrackingAnythingConfig":
        values: Dict[str, Any] = copy.deepcopy(base_config.to_dict())
        for key in (
            "model_type",
            "architectures",
            "_attn_implementation",
            "_attn_implementation_autoset",
        ):
            values.pop(key, None)
        values.update(overrides)
        values["architectures"] = ["TrackingAnythingForConditionalGeneration"]
        return cls(**values)

    def to_dict(self) -> Dict[str, Any]:
        output = super().to_dict()
        output["model_type"] = self.model_type
        output["architectures"] = ["TrackingAnythingForConditionalGeneration"]
        for name in (
            "memory_num_slots",
            "memory_tokens_per_slot",
            "memory_resampler_num_queries",
            "memory_crop_size",
            "memory_crop_scale",
            "memory_num_time_buckets",
            "memory_resampler_layers",
            "memory_num_heads",
            "memory_ffn_dim",
            "memory_dropout",
            "memory_mixer_version",
            "memory_current_num_queries",
            "memory_language_gate_init",
            "memory_current_static_score_lambda_init",
            "memory_current_dynamic_relevance_lambda_init",
            "memory_cross_cross_ffn_dim",
            "memory_cross_cross_residual_gate_init",
            "memory_cross_score_lambda_init",
            "memory_residual_current_residual_gate_init",
            "memory_residual_score_lambda_init",
            "memory_residual_score_lambda_max",
            "memory_readout_readout_ffn_dim",
            "memory_readout_score_lambda_init",
            "memory_readout_score_lambda_max",
            "memory_temporal_score_std_floor",
            "memory_temporal_score_clip",
            "memory_temporal_front_residual_gate",
            "memory_temporal_additive_score_residual_scale",
            "memory_temporal_temporal_layers",
            "memory_temporal_late_bridge_residual_gate_init",
            "memory_temporal_late_bridge_residual_gate_max",
            "memory_temporal_late_bridge_max_score_prior_ratio",
            "memory_patch_patch_gate_hidden_dim",
            "memory_patch_patch_gate_init",
            "memory_patch_patch_fusion_mode",
            "memory_region_region_bias_clip",
            "memory_region_region_bias_scale",
            "memory_region_gate_projection_dim",
            "memory_region_gate_hidden_dim",
            "memory_region_gate_structural_embedding_dim",
            "memory_region_gate_temperature",
            "memory_region_gate_score_transition_fraction",
            "vision_attention_backend",
            "memory_start_token_id",
            "memory_context_token_id",
            "memory_end_token_id",
            "track_query_token_id",
            "box_start_token_id",
            "none_token_id",
            "coordinate_token_start_id",
            "coordinate_token_end_id",
            "ar_loss_reduction",
            "token_loss_weight",
            "mtp_loss_weight",
            "mtp_mask_token_id",
            "mtp_null_token_id",
            "mtp_box_end_token_id",
            "mtp_eos_token_id",
            "bbox_l1_loss_weight",
            "bbox_giou_loss_weight",
            "presence_loss_weight",
            "presence_negative_sample_weight",
            "gate_loss_weight",
            "memory_reject_loss_weight",
            "memory_reject_margin",
            "heatmap_enabled",
            "heatmap_hidden_dim",
            "heatmap_loss_weight",
            "heatmap_sigma_divisor",
            "heatmap_min_sigma_cells",
        ):
            output[name] = getattr(self, name)
        return output
