"""Semantic Grounder with a six-slot memory and the checkpoint prompt contract."""

from __future__ import annotations

from inference.core.checkpoint_metadata import mixer_name
import copy
import json
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch
from PIL import Image

from inference.core.grounder_loading import (
    FORWARD_KEYS,
    GENERATION_KEYS,
    _load_model,
    _move_batch,
    _parse_ar_box,
)
from inference.core.coordinates import (
    _normalized_xyxy_to_pixel_xywh,
)
from inference.core.processing_tracking_anything import (
    IGNORE_INDEX,
    LANGUAGE_PROMPT_MODE,
    TrackingAnythingCollator,
)
from inference.core.slow_fast_sys.dual_head import capture_continuous_head

from inference.core.processor_config import (
    load_training_config,
    memory_attention_score_kwargs,
)


def _valid_xywh(box: Optional[Sequence[float]]) -> bool:
    if box is None:
        return False
    values = np.asarray(box, dtype=np.float64)
    return bool(
        values.shape == (4,)
        and np.isfinite(values).all()
        and values[2] > 0.0
        and values[3] > 0.0
    )


def _clip_xywh(
    box: Optional[Sequence[float]], image_size: tuple[int, int]
) -> Optional[List[float]]:
    if not _valid_xywh(box):
        return None
    width, height = image_size
    x, y, w, h = [float(value) for value in box]
    x1 = min(max(x, 0.0), float(width))
    y1 = min(max(y, 0.0), float(height))
    x2 = min(max(x + w, 0.0), float(width))
    y2 = min(max(y + h, 0.0), float(height))
    clipped = [x1, y1, x2 - x1, y2 - y1]
    return clipped if _valid_xywh(clipped) else None


def _select_dual_box(token_box, continuous_box):
    """Keep valid none/invalid token results; replace only for IoU strictly < .3."""
    if not _valid_xywh(token_box) or not _valid_xywh(continuous_box):
        return token_box, None
    a, b = token_box, continuous_box
    intersection = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    )
    overlap = intersection / (a[2] * a[3] + b[2] * b[3] - intersection)
    return (continuous_box if overlap < 0.3 else token_box), overlap


@dataclass(frozen=True)
class SlowPrediction:
    selected_bbox_xywh: Optional[List[float]]
    selected_branch: Optional[str]
    ar_bbox_xywh: Optional[List[float]]
    ar_status: str
    ar_diagnostic: str
    ar_answer_text: str
    continuous_bbox_xywh: Optional[List[float]]
    continuous_seconds: float
    prompt_mode: str
    prompt_instruction: str
    task_type: str
    memory_frames: List[Optional[int]]
    memory_scores: List[Optional[float]]
    valid_memory_slots: int
    preprocessing_seconds: float
    generation_seconds: float
    total_seconds: float
    decoding_mode: str = "ar"
    mtp_prediction: Optional[Dict[str, object]] = None
    ntp_fallback_used: bool = False
    dual_box_iou: Optional[float] = None

    @property
    def valid(self) -> bool:
        return _valid_xywh(self.selected_bbox_xywh)

    def to_json(self) -> Dict[str, object]:
        return asdict(self)


class TrackingAnythingRuntime:
    """Load a trained TrackingAnything checkpoint with its train contract."""

    def __init__(
        self,
        *,
        config_path: Path,
        checkpoint_path: Path,
        device: Optional[str] = None,
        precision: str = "bfloat16",
        max_new_tokens: int = 64,
        use_continuous_fallback: bool = False,
        decoding_mode: str = "mtp_continuous_iou03",
        vision_attention_backend: Optional[str] = None,
    ) -> None:
        if precision not in ("bfloat16", "float32"):
            raise ValueError("precision must be bfloat16 or float32")
        if decoding_mode not in ("ar", "mtp_first_ar_fallback", "mtp_continuous_iou03"):
            raise ValueError("unsupported slow decoding_mode")
        self.decoding_mode = decoding_mode
        self.config_path = Path(config_path).resolve()
        self.checkpoint_path = Path(checkpoint_path).resolve()
        if self.checkpoint_path.is_dir():
            from inference.core.model_release import load_release_config

            config = load_release_config(self.checkpoint_path)
        else:
            config = json.loads(self.config_path.read_text(encoding="utf-8"))
        if vision_attention_backend is not None:
            if vision_attention_backend not in (
                "auto",
                "sdpa",
                "eager",
                "flash_attention_2",
            ):
                raise ValueError("unsupported vision_attention_backend")
            config["vision_attention_backend"] = vision_attention_backend
        recipe = load_training_config(Path(str(config["training_recipe"])))
        self.model_variant = "Semantic Grounder"
        self.memory_mixer_version = str(
            mixer_name(recipe["model"]["memory_mixer_version"])
        )
        self.score_contract = memory_attention_score_kwargs(recipe)
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if self.device.type != "cuda" and precision == "bfloat16":
            precision = "float32"
        self.precision = precision
        self.max_new_tokens = int(max_new_tokens)
        self.use_continuous_fallback = bool(use_continuous_fallback)
        self.model, self.processor, self.checkpoint_metadata = _load_model(
            config=config,
            checkpoint_path=self.checkpoint_path,
            device=self.device,
        )
        self.collator = TrackingAnythingCollator(
            pad_token_id=self.processor.tokenizer.pad_token_id
        )
        actual_mixer = str(self.model.memory_encoder.mixer_version)
        if actual_mixer != self.memory_mixer_version:
            raise RuntimeError(
                "training/runtime memory mixer mismatch: "
                f"{self.memory_mixer_version!r} != {actual_mixer!r}"
            )
        self.prompt_instruction_template = self.processor.tracking_instruction(
            "{original_language}",
            LANGUAGE_PROMPT_MODE,
            prompt_contract=self.processor.prompt_contract,
        )
        expected_prompt = str(recipe["prompts"]["language"])
        if self.prompt_instruction_template != expected_prompt:
            raise RuntimeError(
                "training/runtime language prompt mismatch: "
                f"{self.prompt_instruction_template!r} != {expected_prompt!r}"
            )

    @property
    def attention_score_source(self) -> str:
        return str(self.score_contract["memory_score_source"])

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _autocast(self):
        if self.device.type == "cuda" and self.precision == "bfloat16":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    def _attention_slots(self, slots: Sequence[Optional[object]]):
        if len(slots) != 6:
            raise ValueError(
                "This released slow model requires exactly six memory slots"
            )
        result = []
        source = str(self.score_contract["memory_score_source"])
        anchor_score = float(self.score_contract["memory_anchor_score"])
        for slot_index, item in enumerate(slots):
            if item is None:
                result.append(None)
                continue
            mapped = copy.copy(item)
            mapped.memory_score = float(
                item.confidence if source == "confidence" else item.memory_score
            )
            if slot_index == 0:
                mapped.memory_score = anchor_score
            result.append(mapped)
        return result

    def _feature(
        self,
        *,
        current_image: Image.Image,
        current_frame: int,
        language: str,
        memory_slots: Sequence[Optional[object]],
    ) -> Dict[str, object]:
        slots = self._attention_slots(memory_slots)
        encoded = self.processor.encode_conversation(
            current_image=current_image,
            language=language,
            answer=None,
            prompt_mode=LANGUAGE_PROMPT_MODE,
        )
        memory = self.processor.memory_processor(
            image_paths=[None if item is None else item.image_path for item in slots],
            memory_images=[
                None if item is None else getattr(item, "image_rgb", None)
                for item in slots
            ],
            memory_image_keys=[
                None if item is None else getattr(item, "image_cache_key", None)
                for item in slots
            ],
            boxes_xywh=[
                (float("nan"),) * 4 if item is None else item.bbox_xywh
                for item in slots
            ],
            frame_indices=[
                -1 if item is None else int(item.frame_idx) for item in slots
            ],
            current_frame_index=int(current_frame),
            scores=[
                float("nan") if item is None else float(item.memory_score)
                for item in slots
            ],
            valid_mask=[item is not None for item in slots],
        )
        feature: Dict[str, object] = dict(encoded)
        feature.update(
            {
                "labels": torch.full_like(encoded["input_ids"], IGNORE_INDEX),
                "memory_pixel_values": memory.pixel_values,
                "memory_grid_hws": memory.grid_hws,
                "memory_slot_ids": memory.slot_ids,
                "memory_region_coverage": memory.region_coverage,
                "memory_relative_frame_gaps": memory.relative_frame_gaps,
                "memory_scores": memory.scores,
                "memory_slot_valid_mask": memory.valid_mask,
                "target_boxes_xyxy": torch.zeros(4, dtype=torch.float32),
                "target_presence": torch.tensor(1.0, dtype=torch.float32),
                "metadata": {"frame_idx": int(current_frame)},
            }
        )
        if int(feature["memory_token_mask"].sum()) != 48:
            raise RuntimeError("slow prompt must contain exactly 48 memory positions")
        if int(feature["track_query_mask"].sum()) != 1:
            raise RuntimeError("slow prompt must contain exactly one TRACK_QUERY")
        return feature

    def _move_input_batch(self, batch):
        return _move_batch(batch, self.device)

    def _decode_box(self, generation_inputs, image_size):
        def decode(mtp):
            relaxed = getattr(self, "relaxed_sync", False)
            if not relaxed:
                self._sync()
            started = time.perf_counter()
            with torch.inference_mode(), self._autocast():
                generate = self.model.generate_hybrid if mtp else self.model.generate_ar
                generated = generate(
                    **generation_inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    pad_token_id=self.processor.tokenizer.eos_token_id,
                    **({"stop_after_first_box": True} if mtp else {}),
                )
            if not relaxed:
                self._sync()
            seconds = time.perf_counter() - started
            token_ids = generated[0].detach().cpu().tolist()
            if relaxed:
                # D2H is the required completion barrier; include that wait.
                seconds = time.perf_counter() - started
            text = self.processor.tokenizer.decode(
                token_ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            status, normalized, diagnostic = _parse_ar_box(text)
            box = (
                None
                if normalized is None
                else _clip_xywh(
                    _normalized_xyxy_to_pixel_xywh(normalized, image_size), image_size
                )
            )
            if status == "valid_box" and box is None:
                status, diagnostic = (
                    "invalid_geometry",
                    "box_invalid_after_pixel_clipping",
                )
            result = dict(
                box=box,
                status=status,
                diagnostic=diagnostic,
                text=text,
                seconds=seconds,
            )
            if mtp:
                result["generation_diagnostics"] = dict(
                    getattr(self.model, "last_generation_diagnostics", {})
                )
            return result

        is_mtp = self.decoding_mode in ("mtp_first_ar_fallback", "mtp_continuous_iou03")
        initial = decode(is_mtp)
        fallback = is_mtp and initial["status"] not in ("valid_box", "valid_none")
        # Re-run AR on the original prompt, never on a malformed MTP prefix.
        final = decode(False) if fallback else initial
        seconds = initial["seconds"] + (final["seconds"] if fallback else 0.0)
        return final, initial if is_mtp else None, fallback, seconds

    def localize(
        self,
        *,
        current_image: Image.Image,
        current_frame: int,
        language: str,
        memory_slots: Sequence[Optional[object]],
        allow_continuous_for_none: bool = True,
    ) -> SlowPrediction:
        total_started = time.perf_counter()
        preprocess_started = time.perf_counter()
        attention_slots = self._attention_slots(memory_slots)
        feature = self._feature(
            current_image=current_image,
            current_frame=current_frame,
            language=language,
            memory_slots=memory_slots,
        )
        batch = self._move_input_batch(self.collator([feature]))
        generation_inputs = {
            key: value for key, value in batch.items() if key in GENERATION_KEYS
        }
        preprocessing_seconds = time.perf_counter() - preprocess_started

        dual_box = self.decoding_mode == "mtp_continuous_iou03"
        capture = (
            capture_continuous_head(self.model, batch["track_query_mask"])
            if dual_box
            else nullcontext(None)
        )
        with torch.inference_mode(), self._autocast(), capture as captured:
            decoded, mtp_prediction, ntp_fallback_used, generation_seconds = (
                self._decode_box(generation_inputs, current_image.size)
            )
        # Legacy ar_* fields describe the final token-decoded prediction for
        # existing none/invalid consumers. decoding_mode and selected_branch
        # identify the actual decoder; mtp_prediction preserves the first try.
        ar_status = decoded["status"]
        ar_diagnostic = decoded["diagnostic"]
        answer_text = decoded["text"]
        ar_bbox = decoded["box"]

        continuous_bbox = None
        continuous_seconds = 0.0
        selected_branch = (
            (
                "ar_fallback"
                if ntp_fallback_used
                else "mtp_first"
                if self.decoding_mode != "ar"
                else "ar"
            )
            if ar_bbox is not None
            else None
        )
        selected_bbox = ar_bbox
        dual_box_iou = None
        if dual_box:
            if not captured:
                raise RuntimeError(
                    "MTP prefill did not produce a continuous-head readout"
                )
            continuous_started = time.perf_counter()
            # Preserve BF16 coordinate arithmetic to match standalone head output.
            box = captured["boxes_cxcywh"][0].detach()
            normalized = (
                torch.cat((box[:2] - box[2:] / 2, box[:2] + box[2:] / 2))
                .float()
                .cpu()
                .numpy()
            )
            continuous_bbox = _clip_xywh(
                _normalized_xyxy_to_pixel_xywh(normalized, current_image.size),
                current_image.size,
            )
            selected_bbox, dual_box_iou = _select_dual_box(ar_bbox, continuous_bbox)
            if dual_box_iou is not None and dual_box_iou < 0.3:
                selected_branch = "continuous_disagreement"
            # Head forward is already included in generation_seconds; only
            # conversion and selection are counted here, without double counting.
            continuous_seconds = time.perf_counter() - continuous_started
        if (
            selected_bbox is None
            and self.use_continuous_fallback
            and not dual_box
            and (allow_continuous_for_none or ar_status != "valid_none")
        ):
            forward_inputs = {
                key: value for key, value in batch.items() if key in FORWARD_KEYS
            }
            self._sync()
            continuous_started = time.perf_counter()
            with torch.inference_mode(), self._autocast():
                continuous = self.model(**forward_inputs)
            self._sync()
            continuous_seconds = time.perf_counter() - continuous_started
            normalized = continuous.pred_boxes_xyxy[0].detach().float().cpu().numpy()
            continuous_bbox = _clip_xywh(
                _normalized_xyxy_to_pixel_xywh(normalized, current_image.size),
                current_image.size,
            )
            if continuous_bbox is not None:
                selected_bbox = continuous_bbox
                selected_branch = "continuous_fallback"

        memory_frames = [
            None if item is None else int(item.frame_idx) for item in attention_slots
        ]
        memory_scores = [
            None if item is None else float(item.memory_score)
            for item in attention_slots
        ]
        return SlowPrediction(
            selected_bbox_xywh=selected_bbox,
            selected_branch=selected_branch,
            ar_bbox_xywh=ar_bbox,
            ar_status=ar_status,
            ar_diagnostic=ar_diagnostic,
            ar_answer_text=answer_text,
            continuous_bbox_xywh=continuous_bbox,
            continuous_seconds=continuous_seconds,
            prompt_mode=LANGUAGE_PROMPT_MODE,
            prompt_instruction=self.processor.tracking_instruction(
                language,
                LANGUAGE_PROMPT_MODE,
                prompt_contract=self.processor.prompt_contract,
            ),
            task_type=(
                "t1_no_memory_language"
                if not any(item is not None for item in attention_slots)
                else "t2_memory_language"
            ),
            memory_frames=memory_frames,
            memory_scores=memory_scores,
            valid_memory_slots=sum(item is not None for item in attention_slots),
            preprocessing_seconds=preprocessing_seconds,
            generation_seconds=generation_seconds,
            total_seconds=time.perf_counter() - total_started,
            decoding_mode=self.decoding_mode,
            mtp_prediction=mtp_prediction,
            ntp_fallback_used=ntp_fallback_used,
            dual_box_iou=dual_box_iou,
        )

    def metadata(self) -> Mapping[str, object]:
        return {
            "name": "TrackingAnything",
            "model_variant": self.model_variant,
            "memory_mixer_version": self.memory_mixer_version,
            "config": str(self.config_path),
            "checkpoint": str(self.checkpoint_path),
            "checkpoint_metadata": dict(self.checkpoint_metadata),
            "memory_attention_score_contract": dict(self.score_contract),
            "output_branch": self.decoding_mode,
            "dual_box_iou_threshold": 0.3
            if self.decoding_mode == "mtp_continuous_iou03"
            else None,
            "continuous_head_execution": "shared_mtp_prefill"
            if self.decoding_mode == "mtp_continuous_iou03"
            else "optional_separate_fallback",
            "valid_none_policy": "preserve_without_ntp_retry",
            "legacy_ar_fields": "final token-decoded result; inspect selected_branch for decoder",
            "invalid_ar_policy": (
                "continuous_bbox_then_keep_lorat_if_both_invalid"
                if self.use_continuous_fallback
                and self.decoding_mode != "mtp_continuous_iou03"
                else "keep_lorat_state_without_reset"
            ),
            "use_continuous_fallback": self.use_continuous_fallback,
            "precision": self.precision,
            "max_new_tokens": self.max_new_tokens,
            "language_prompt_template": self.prompt_instruction_template,
        }


__all__ = ["SlowPrediction", "TrackingAnythingRuntime"]
