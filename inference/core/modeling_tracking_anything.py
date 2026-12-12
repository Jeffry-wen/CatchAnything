"""Memory-augmented LocateAnything model for language-guided tracking."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
import types
from typing import Dict, List, Optional, Sequence, Tuple, Union
import weakref

import torch
from torch import nn
import torch.nn.functional as F
from transformers import GenerationConfig
from transformers.generation import GenerationMixin
from transformers.utils import ModelOutput

from eaglevl.model.locany.modeling_locateanything import (
    IGNORE_INDEX,
    LocateAnythingForConditionalGeneration,
)
from eaglevl.model.locany.modeling_qwen2 import Qwen2ForCausalLM
from eaglevl.model.moon_vit.modeling_vit import MoonVitPretrainedModel

from .configuration_tracking_anything import TrackingAnythingConfig
from .memory_modules import MemoryTokenEncoder, normalized_log_memory_scores


class TrackingQwen2ForCausalLM(Qwen2ForCausalLM, GenerationMixin):
    """Restore GenerationMixin removed from PreTrainedModel in Transformers 4.50."""

    # The vendored Qwen method reads the removed DynamicCache.seen_tokens
    # attribute.  The current generic implementation uses cache_position and
    # is compatible with Transformers >=4.50.
    prepare_inputs_for_generation = GenerationMixin.prepare_inputs_for_generation


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    center, size = boxes[..., :2], boxes[..., 2:]
    half = 0.5 * size
    return torch.cat((center - half, center + half), dim=-1)


def box_xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    top_left, bottom_right = boxes[..., :2], boxes[..., 2:]
    return torch.cat(((top_left + bottom_right) * 0.5, bottom_right - top_left), dim=-1)


def paired_generalized_box_iou(
    predicted_xyxy: torch.Tensor,
    target_xyxy: torch.Tensor,
) -> torch.Tensor:
    """Generalized IoU for aligned pairs of boxes, returning shape ``[B]``."""

    pred_tl, pred_br = predicted_xyxy[..., :2], predicted_xyxy[..., 2:]
    target_tl, target_br = target_xyxy[..., :2], target_xyxy[..., 2:]
    pred_area = (pred_br - pred_tl).clamp_min(0).prod(dim=-1)
    target_area = (target_br - target_tl).clamp_min(0).prod(dim=-1)

    intersection_tl = torch.maximum(pred_tl, target_tl)
    intersection_br = torch.minimum(pred_br, target_br)
    intersection = (intersection_br - intersection_tl).clamp_min(0).prod(dim=-1)
    union = pred_area + target_area - intersection
    iou = intersection / union.clamp_min(1e-7)

    enclosing_tl = torch.minimum(pred_tl, target_tl)
    enclosing_br = torch.maximum(pred_br, target_br)
    enclosing_area = (enclosing_br - enclosing_tl).clamp_min(0).prod(dim=-1)
    return iou - (enclosing_area - union) / enclosing_area.clamp_min(1e-7)


def per_sample_ar_cross_entropy(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    lm_head_weight: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Average AR CE within each sample, then equally across valid samples."""

    shifted_labels = labels[..., 1:].contiguous()
    shifted_hidden = hidden_states[..., :-1, :].contiguous()
    valid = shifted_labels.ne(IGNORE_INDEX)
    batch_size = labels.shape[0]
    zero = hidden_states.sum() * 0.0
    if not valid.any():
        return (
            zero,
            torch.zeros(batch_size, device=hidden_states.device, dtype=torch.float32),
            valid.sum(dim=1),
        )

    logits = F.linear(
        shifted_hidden[valid],
        lm_head_weight,
    ).float()
    token_losses = F.cross_entropy(
        logits,
        shifted_labels[valid],
        reduction="none",
    )
    sample_indices = torch.arange(batch_size, device=labels.device)[:, None].expand_as(
        shifted_labels
    )[valid]
    per_sample_sums = torch.zeros(
        batch_size, device=token_losses.device, dtype=token_losses.dtype
    )
    per_sample_sums.scatter_add_(0, sample_indices, token_losses)
    token_counts = valid.sum(dim=1)
    has_labels = token_counts.gt(0)
    per_sample_losses = per_sample_sums / token_counts.clamp_min(1).to(
        token_losses.dtype
    )
    return (
        per_sample_losses[has_labels].mean(),
        per_sample_losses,
        token_counts,
    )


def build_box_mtp_layout(input_ids, labels, key_valid, position_ids, config):
    """LocateAnything aligned 6-token blocks, using explicit label boundaries.

    Appended blocks see their own anchor/masks bidirectionally and the original
    *committed prefix strictly before the anchor*. They never see their own
    ground-truth targets, future answers, or other uncommitted mask blocks.
    This is the upstream create_block_diff_mask_by_pe_4d training semantics.
    The original NTP region remains causal and cannot see the appended blocks.
    """
    ids = [
        config.mtp_mask_token_id,
        config.mtp_null_token_id,
        config.mtp_box_end_token_id,
        config.mtp_eos_token_id,
    ]
    if any(x is None for x in ids) or len(set(ids)) != 4:
        raise ValueError("MTP requires distinct native mask/null/box-end/EOS token IDs")
    batch, length = input_ids.shape
    if labels.shape != input_ids.shape:
        raise ValueError("MTP labels must align with input_ids")
    if position_ids is None:
        position_ids = torch.arange(length, device=input_ids.device)[None].expand(
            batch, -1
        )
    blocks = []
    for b in range(batch):
        positions = labels[b].ne(IGNORE_INDEX).nonzero().flatten()
        if not len(positions) or int(positions[0]) == 0:
            raise ValueError(
                "MTP requires a nonempty assistant answer and its prompt anchor"
            )
        start, end = int(positions[0]), int(positions[-1]) + 1
        if len(positions) != end - start or not torch.equal(
            labels[b, start:end], input_ids[b, start:end]
        ):
            raise ValueError(
                "MTP requires contiguous, aligned box-only assistant labels"
            )
        if (
            int(labels[b, start]) != config.box_start_token_id
            or int(labels[b, end - 1]) != config.mtp_eos_token_id
        ):
            raise ValueError("MTP expects box-only answer ending with assistant EOS")
        if not bool(key_valid[b, start - 1 : end].all()):
            raise ValueError(
                "MTP answer/anchor intersects padding or an empty memory slot"
            )
        row = []
        cursor = start
        while cursor < end:
            stop = min(cursor + 6, end)
            for p in range(cursor, stop):
                tok = int(input_ids[b, p])
                if tok == config.mtp_eos_token_id:
                    stop = p if p > cursor else p + 1
                    break
                if tok == config.mtp_box_end_token_id:
                    stop = p + 1
                    break
            row.append((cursor - 1, cursor, stop))
            cursor = stop
        blocks.append(row)
    tail = 6 * max(map(len, blocks))
    tail_ids = input_ids.new_full((batch, tail), config.mtp_mask_token_id)
    targets = labels.new_full((batch, tail), IGNORE_INDEX)
    pos = input_ids.new_zeros(batch, length + tail)
    pos[:, :length] = position_ids
    valid = torch.cat([key_valid, key_valid.new_zeros(batch, tail)], dim=1)
    allowed = torch.zeros(
        batch,
        1,
        length + tail,
        length + tail,
        device=input_ids.device,
        dtype=torch.bool,
    )
    allowed[:, :, :length, :length] = torch.ones(
        length, length, device=input_ids.device, dtype=torch.bool
    ).tril()
    anchors = []
    for b, row in enumerate(blocks):
        for k, (anchor, start, stop) in enumerate(row):
            t = 6 * k
            tail_ids[b, t] = input_ids[b, anchor]
            targets[b, t : t + 6] = config.mtp_null_token_id
            targets[b, t : t + stop - start] = labels[b, start:stop]
            pos[b, length + t : length + t + 6] = position_ids[
                b, anchor
            ] + torch.arange(6, device=input_ids.device)
            valid[b, length + t : length + t + 6] = True
            allowed[b, 0, length + t : length + t + 6, :anchor] = True
            allowed[b, 0, length + t : length + t + 6, length + t : length + t + 6] = (
                True
            )
            anchors.append((b, t, anchor))
        # Unused query rows attend a safe key but are not keys or loss targets.
        if 6 * len(row) < tail:
            safe = int(key_valid[b].nonzero()[0])
            allowed[b, 0, length + 6 * len(row) :, safe] = True
    allowed &= valid[:, None, None, :]
    return tail_ids, targets, pos, valid, allowed, anchors


def ar_presence_margin_from_teacher_forcing(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    box_start_token_id: int,
    none_token_id: int,
    coordinate_token_start_id: int,
    coordinate_token_end_id: int,
) -> torch.Tensor:
    """Return positive-is-present AR margins at the token after ``<box>``.

    The margin compares the best coordinate-token logit with the native
    ``none`` token.  This exactly matches the restricted greedy decision and
    avoids the cardinality bias that a log-sum-exp over 1001 coordinate tokens
    would introduce.  It is a diagnostic/readout of the ordinary AR
    distribution and introduces no additional head or loss.
    """

    if coordinate_token_end_id < coordinate_token_start_id:
        raise ValueError("coordinate token range is inverted")
    box_positions = labels.eq(int(box_start_token_id))
    if not torch.all(box_positions.sum(dim=1).eq(1)):
        raise ValueError(
            "AR presence readout requires exactly one supervised <box> token"
        )
    decision_hidden = hidden_states[box_positions].reshape(
        hidden_states.shape[0],
        hidden_states.shape[-1],
    )
    output_ids = torch.cat(
        (
            torch.tensor(
                [int(none_token_id)],
                device=hidden_states.device,
                dtype=torch.long,
            ),
            torch.arange(
                int(coordinate_token_start_id),
                int(coordinate_token_end_id) + 1,
                device=hidden_states.device,
                dtype=torch.long,
            ),
        )
    )
    selected_weight = lm_head_weight.index_select(0, output_ids)
    selected_logits = F.linear(decision_hidden, selected_weight).float()
    none_logit = selected_logits[:, 0]
    best_coordinate_logit = selected_logits[:, 1:].amax(dim=-1)
    return best_coordinate_logit - none_logit


class ContinuousBBoxHead(nn.Module):
    """Predict normalized ``(cx, cy, w, h)`` and target presence."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.box_mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 4),
        )
        self.presence = nn.Linear(dim, 1)
        # A tiny non-zero output projection preserves the neutral prediction
        # while allowing gradients to reach the preceding MLP and query feature
        # on the first optimization step.
        nn.init.normal_(self.box_mlp[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.box_mlp[-1].bias)
        nn.init.normal_(self.presence.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.presence.bias)

    def forward(self, hidden: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden = self.norm(hidden)
        return torch.sigmoid(self.box_mlp(hidden)), self.presence(hidden).squeeze(-1)


def _fixed_2d_sincos_position_encoding(
    height: int,
    width: int,
    dim: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return row-major [H*W,D] 2-D sine/cosine positions."""

    if height <= 0 or width <= 0 or dim <= 0 or dim % 4:
        raise ValueError("2-D sine/cosine dimensions must be positive and D%4=0")
    quarter = dim // 4
    omega = torch.arange(quarter, device=device, dtype=torch.float32)
    omega = 1.0 / (10000.0 ** (omega / max(quarter, 1)))
    y = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) / height
    x = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) / width
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    y_phase = yy.reshape(-1, 1) * omega.reshape(1, -1)
    x_phase = xx.reshape(-1, 1) * omega.reshape(1, -1)
    return torch.cat(
        (y_phase.sin(), y_phase.cos(), x_phase.sin(), x_phase.cos()), dim=-1
    ).to(dtype=dtype)


class TargetHeatmapDecoder(nn.Module):
    """Decode a target-conditioned distribution over final-layer image patches.

    The spatial stream is the final Qwen hidden state at each current-image
    token.  The target stream is the final Qwen TRACK_QUERY hidden state.  The
    explicit product retains template/search matching evidence, while
    concatenation prevents either source from being destroyed before the MLP.
    """

    def __init__(self, dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        if hidden_dim <= 0 or hidden_dim % 4:
            raise ValueError("heatmap hidden dimension must be divisible by four")
        self.hidden_dim = int(hidden_dim)
        self.image_norm = nn.LayerNorm(dim)
        self.track_norm = nn.LayerNorm(dim)
        self.image_projection = nn.Linear(dim, hidden_dim)
        self.track_projection = nn.Linear(dim, hidden_dim)
        self.fusion = nn.Linear(3 * hidden_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, 1)
        nn.init.normal_(self.output.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.output.bias)

    def forward(
        self,
        image_hidden: torch.Tensor,
        track_hidden: torch.Tensor,
        grid_hw: Tuple[int, int],
    ) -> torch.Tensor:
        height, width = (int(value) for value in grid_hw)
        if image_hidden.ndim != 2 or track_hidden.ndim != 1:
            raise ValueError("heatmap inputs must be [P,D] and [D]")
        if image_hidden.shape[0] != height * width:
            raise ValueError(
                "current-image token count does not match the merged 2-D grid"
            )
        image = self.image_projection(self.image_norm(image_hidden))
        image = image + _fixed_2d_sincos_position_encoding(
            height,
            width,
            self.hidden_dim,
            device=image.device,
            dtype=image.dtype,
        )
        track = self.track_projection(self.track_norm(track_hidden))
        track = track.unsqueeze(0).expand_as(image)
        fused = torch.cat((image, track, image * track), dim=-1)
        logits = self.output(F.gelu(self.fusion(fused))).squeeze(-1)
        return logits


def normalized_gaussian_heatmap_kl(
    logits: torch.Tensor,
    target_xyxy: torch.Tensor,
    grid_hw: Tuple[int, int],
    *,
    sigma_divisor: float = 6.0,
    min_sigma_cells: float = 0.5,
) -> torch.Tensor:
    """Grid-size-normalized KL(GT Gaussian || predicted spatial softmax)."""

    height, width = (int(value) for value in grid_hw)
    if logits.shape != (height * width,):
        raise ValueError("heatmap logits do not match grid shape")
    if height * width <= 1:
        raise ValueError("heatmap grid must contain at least two cells")
    if target_xyxy.shape != (4,) or not torch.isfinite(target_xyxy).all():
        raise ValueError("heatmap target must be one finite normalized xyxy box")
    box = target_xyxy.float().clamp(0.0, 1.0)
    if bool((box[2:] < box[:2]).any()):
        raise ValueError("heatmap target box has inverted corners")
    center_x = 0.5 * (box[0] + box[2]) * width
    center_y = 0.5 * (box[1] + box[3]) * height
    sigma_x = torch.clamp(
        (box[2] - box[0]) * width / float(sigma_divisor),
        min=float(min_sigma_cells),
    )
    sigma_y = torch.clamp(
        (box[3] - box[1]) * height / float(sigma_divisor),
        min=float(min_sigma_cells),
    )
    y = torch.arange(height, device=logits.device, dtype=torch.float32) + 0.5
    x = torch.arange(width, device=logits.device, dtype=torch.float32) + 0.5
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    gaussian_logits = -0.5 * (
        ((xx - center_x) / sigma_x).square() + ((yy - center_y) / sigma_y).square()
    )
    log_target = F.log_softmax(gaussian_logits.reshape(-1), dim=0)
    target = log_target.exp()
    log_prediction = F.log_softmax(logits.float(), dim=0)
    kl = (target * (log_target - log_prediction)).sum()
    return kl / math.log(height * width)


@dataclass
class TrackingAnythingOutput(ModelOutput):
    """Compact by default; large feature tensors are opt-in."""

    loss: Optional[torch.Tensor] = None
    token_loss: Optional[torch.Tensor] = None
    mtp_loss: Optional[torch.Tensor] = None
    mtp_loss_per_sample: Optional[torch.Tensor] = None
    mtp_supervised_token_count: Optional[torch.Tensor] = None
    token_loss_per_sample: Optional[torch.Tensor] = None
    supervised_token_count: Optional[torch.Tensor] = None
    bbox_l1_loss: Optional[torch.Tensor] = None
    bbox_giou_loss: Optional[torch.Tensor] = None
    presence_loss: Optional[torch.Tensor] = None
    # Sufficient statistics for exact effective-batch/DDP reduction. Component
    # losses above retain their standalone local-batch mathematical definitions.
    loss_numerators: Optional[Dict[str, torch.Tensor]] = None
    loss_denominators: Optional[Dict[str, torch.Tensor]] = None
    gate_loss: Optional[torch.Tensor] = None
    memory_reject_loss: Optional[torch.Tensor] = None
    memory_reject_slot_attention: Optional[torch.Tensor] = None
    heatmap_loss: Optional[torch.Tensor] = None
    heatmap_logits: Optional[Tuple[torch.Tensor, ...]] = None
    heatmap_grid_hws: Optional[torch.Tensor] = None
    memory_gate_scores: Optional[torch.Tensor] = None
    effective_memory_scores: Optional[torch.Tensor] = None
    logits: Optional[torch.Tensor] = None
    pred_boxes_cxcywh: Optional[torch.Tensor] = None
    pred_boxes_xyxy: Optional[torch.Tensor] = None
    presence_logits: Optional[torch.Tensor] = None
    ar_presence_logits: Optional[torch.Tensor] = None
    last_hidden_state: Optional[torch.Tensor] = None
    current_image_hidden_states: Optional[Tuple[torch.Tensor, ...]] = None
    memory_tokens: Optional[torch.Tensor] = None
    memory_token_valid_mask: Optional[torch.Tensor] = None
    memory_diagnostics: Optional[Dict[str, torch.Tensor]] = None
    # Opt-in only: one [B,H,L,L] tensor per decoder layer. This is intended
    # for attention audits and is never returned by the default training path.
    llm_attentions: Optional[Tuple[torch.Tensor, ...]] = None
    # Opt-in only: embedding output followed by one hidden state per decoder
    # layer.  Keeping this separate from ``last_hidden_state`` makes
    # layer-wise causal diagnostics possible without changing training-time
    # outputs or checkpoint semantics.
    llm_hidden_states: Optional[Tuple[torch.Tensor, ...]] = None
    past_key_values: Optional[Tuple] = None


def _merge_key_validity_into_4d_mask(
    base_mask: torch.Tensor,
    key_valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Apply a per-key valid mask to a LocateAnything 4-D additive mask."""

    if not torch.is_tensor(base_mask) or base_mask.ndim != 4:
        raise TypeError(
            "TrackingAnything empty-slot masking requires a 4-D SDPA/Eager "
            "attention mask"
        )
    batch, _, _, key_length = base_mask.shape
    if key_valid_mask.shape[0] != batch:
        raise ValueError("LLM key mask batch size mismatch")
    valid = key_valid_mask.to(device=base_mask.device, dtype=torch.bool)
    if valid.shape[-1] < key_length:
        # During no-cache generation newly appended output tokens are valid.
        valid = F.pad(valid, (0, key_length - valid.shape[-1]), value=True)
    elif valid.shape[-1] > key_length:
        valid = valid[:, :key_length]
    return base_mask.masked_fill(~valid[:, None, None, :], -torch.inf)


def _make_causal_4d_mask(
    inputs_embeds: torch.Tensor,
    past_key_values_length: int,
) -> torch.Tensor:
    """Standard autoregressive mask for training and cached generation."""

    batch, query_length, _ = inputs_embeds.shape
    key_length = int(past_key_values_length) + query_length
    device = inputs_embeds.device
    query_positions = torch.arange(
        past_key_values_length,
        past_key_values_length + query_length,
        device=device,
    )[:, None]
    key_positions = torch.arange(key_length, device=device)[None, :]
    allowed = key_positions <= query_positions
    mask = torch.full(
        (batch, 1, query_length, key_length),
        -torch.inf,
        device=device,
        dtype=inputs_embeds.dtype,
    )
    return mask.masked_fill(allowed[None, None, :, :], 0.0)


@contextmanager
def _temporary_llm_key_mask(
    decoder: nn.Module,
    key_valid_mask: torch.Tensor,
    explicit_allowed: Optional[torch.Tensor] = None,
):
    """Inject true empty-slot key masking into LocateAnything's custom Qwen.

    The upstream Qwen implementation rebuilds its attention mask internally and
    ignores the ordinary 2-D padding mask.  This scoped wrapper modifies the
    rebuilt 4-D mask without changing the LocateAnything source tree.
    """

    implementation = getattr(decoder, "_attn_implementation", None)
    if implementation not in ("sdpa", "eager"):
        raise NotImplementedError(
            "Fixed empty memory slots require Qwen SDPA/Eager attention; "
            f"got {implementation!r}. Magi arbitrary-hole plans are not yet "
            "supported."
        )
    original = decoder._create_attention_mask

    def create_tracking_mask(*args, **kwargs):
        inputs_embeds = kwargs.get("inputs_embeds")
        if inputs_embeds is None:
            # Positional calling is not used by the current Qwen, but preserve
            # an explicit fallback if its signature changes.
            mask = original(*args, **kwargs)
        else:
            # Tracking bbox text is trained with standard autoregressive
            # semantics from the first supervised token to the end token.
            if explicit_allowed is None:
                mask = _make_causal_4d_mask(
                    inputs_embeds,
                    int(kwargs.get("past_key_values_length", 0)),
                )
            else:
                past_length = int(kwargs.get("past_key_values_length", 0))
                query_length = inputs_embeds.shape[1]
                if explicit_allowed.shape[-2:] != (
                    query_length,
                    past_length + query_length,
                ):
                    raise ValueError(
                        "Explicit tracking attention mask/cache shape mismatch"
                    )
                mask = torch.zeros(
                    explicit_allowed.shape,
                    device=inputs_embeds.device,
                    dtype=inputs_embeds.dtype,
                ).masked_fill(~explicit_allowed, -torch.inf)
        return _merge_key_validity_into_4d_mask(mask, key_valid_mask)

    decoder._create_attention_mask = create_tracking_mask
    try:
        yield
    finally:
        decoder._create_attention_mask = original


class SparseLLMMemoryScoreBias(nn.Module):
    """Apply the same bounded score prior at every selected Qwen layer.

    Runtime context contains only detached input metadata.  This is deliberate:
    gradient-checkpoint recomputation happens after the outer model forward has
    returned, so selected attention layers must be able to reconstruct their
    additive mask without retaining an autograd graph from the first pass.
    """

    def __init__(
        self,
        layer_indices: Sequence[int],
        *,
        score_clip: float,
        per_layer_prior_ratio: float,
    ) -> None:
        super().__init__()
        layers = tuple(int(index) for index in layer_indices)
        if not layers or tuple(sorted(set(layers))) != layers:
            raise ValueError("layer_indices must be non-empty, sorted, unique")
        if score_clip <= 0.0:
            raise ValueError("score_clip must be positive")
        if per_layer_prior_ratio <= 1.0:
            raise ValueError("per_layer_prior_ratio must exceed one")
        self.layer_indices = layers
        self.layer_to_offset = {
            layer_index: offset for offset, layer_index in enumerate(self.layer_indices)
        }
        self.score_clip = float(score_clip)
        self.per_layer_prior_ratio = float(per_layer_prior_ratio)
        self.register_buffer(
            "score_bias_beta",
            torch.tensor(
                math.log(self.per_layer_prior_ratio) / (2.0 * self.score_clip),
                dtype=torch.float32,
            ),
            persistent=True,
        )
        self._runtime_key_score_z: Optional[torch.Tensor] = None
        self._runtime_memory_end_positions: Optional[torch.Tensor] = None

    def set_runtime_context(
        self,
        key_score_z: torch.Tensor,
        memory_end_positions: torch.Tensor,
    ) -> None:
        if key_score_z.ndim != 2:
            raise ValueError("key_score_z must have shape [B, K_prefix]")
        if memory_end_positions.shape != (key_score_z.shape[0],):
            raise ValueError("memory_end_positions must have shape [B]")
        # Scores and token positions are input metadata, not differentiable
        # model outputs. Keeping detached tensors is safe for DDP checkpoint
        # recomputation and avoids holding a completed forward graph alive.
        self._runtime_key_score_z = key_score_z.detach()
        self._runtime_memory_end_positions = memory_end_positions.detach().long()

    def add_to_attention_mask(
        self,
        layer_index: int,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if layer_index not in self.layer_to_offset:
            raise ValueError("requested layer is not score-biased")
        if attention_mask is None or attention_mask.ndim != 4:
            raise TypeError(
                "Decoder bias sparse LLM score bias requires a 4-D additive mask"
            )
        if (
            self._runtime_key_score_z is None
            or self._runtime_memory_end_positions is None
        ):
            raise RuntimeError("Decoder bias LLM score-bias context was not prepared")
        batch, heads, query_length, key_length = attention_mask.shape
        if heads != 1:
            raise ValueError("Decoder bias expects a head-shared additive mask")
        key_score_z = self._runtime_key_score_z.to(
            device=attention_mask.device,
            dtype=torch.float32,
        )
        if key_score_z.shape[0] != batch:
            raise ValueError("runtime score-bias batch size drifted")
        if key_score_z.shape[-1] < key_length:
            key_score_z = F.pad(
                key_score_z,
                (0, key_length - key_score_z.shape[-1]),
                value=0.0,
            )
        else:
            key_score_z = key_score_z[:, :key_length]

        # In cached AR decoding, K includes the prefix and previous outputs,
        # while Q normally contains only the newest token. Absolute query
        # positions are therefore [K-Q, ..., K-1].
        past_length = key_length - query_length
        if past_length < 0:
            raise ValueError("attention query length exceeds key length")
        query_positions = torch.arange(
            past_length,
            past_length + query_length,
            device=attention_mask.device,
        )[None, :]
        memory_end = self._runtime_memory_end_positions.to(
            device=attention_mask.device
        )[:, None]
        eligible_queries = query_positions.gt(memory_end).float()
        score_bias = (
            eligible_queries[:, None, :, None]
            * key_score_z[:, None, None, :]
            * self.score_bias_beta.float()
        )
        return attention_mask + score_bias.to(attention_mask.dtype)

    def diagnostics(self) -> Dict[str, torch.Tensor]:
        return {
            "llm_score_bias_layer_indices": torch.tensor(
                self.layer_indices,
                device=self.score_bias_beta.device,
                dtype=torch.long,
            ),
            "llm_score_bias_beta": self.score_bias_beta,
            "llm_score_bias_per_layer_prior_ratio": torch.tensor(
                self.per_layer_prior_ratio,
                device=self.score_bias_beta.device,
                dtype=torch.float32,
            ),
        }


def _score_biased_qwen_attention_forward(
    attention_module: nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value=None,
    output_attentions: bool = False,
    use_cache: bool = False,
    **kwargs,
):
    """Instance-level wrapper preserving the vendored Qwen module layout."""

    controller_ref = attention_module._tracking_score_bias_controller_ref
    controller = controller_ref()
    if controller is None:
        raise RuntimeError("Decoder bias score-bias controller was released")
    layer_index = int(attention_module._tracking_score_bias_layer_index)
    biased_mask = controller.add_to_attention_mask(
        layer_index,
        attention_mask,
    )
    # The instance owns this patched forward; the class method remains the
    # original eager/SDPA implementation, so this call cannot recurse.
    return type(attention_module).forward(
        attention_module,
        hidden_states=hidden_states,
        attention_mask=biased_mask,
        position_ids=position_ids,
        past_key_value=past_key_value,
        output_attentions=output_attentions,
        use_cache=use_cache,
        **kwargs,
    )


class TrackingAnythingForConditionalGeneration(LocateAnythingForConditionalGeneration):
    """LocateAnything-3B plus a fixed-length six-frame memory prefix."""

    config_class = TrackingAnythingConfig

    def __init__(
        self,
        config: TrackingAnythingConfig,
        vision_model=None,
        language_model=None,
    ) -> None:
        # LoRA must be attached only after the tokenizer and tied vocabulary
        # tensors have been synchronized by the processor.
        configured_track_id = getattr(config, "track_query_token_id", None)
        configured_vocab_size = int(config.text_config.vocab_size)
        self._tracking_tokenizer_aligned = (
            configured_track_id is not None
            and 0 <= int(configured_track_id) < configured_vocab_size
        )
        # Enforce an attention backend that supports arbitrary empty-slot holes.
        config.text_config._attn_implementation = "sdpa"
        config._attn_implementation = "sdpa"
        config._attn_implementation_internal = "sdpa"
        if vision_model is None:
            vision_backend = config.vision_attention_backend
            if vision_backend == "auto":
                vision_backend = (
                    "flash_attention_2" if torch.cuda.is_available() else "sdpa"
                )
            config.vision_config._attn_implementation = vision_backend
            config.vision_config._attn_implementation_internal = vision_backend
            vision_model = MoonVitPretrainedModel(config.vision_config)
        if (
            language_model is None
            and config.text_config.architectures[0] == "Qwen2ForCausalLM"
        ):
            language_model = TrackingQwen2ForCausalLM(config.text_config)
        elif (
            language_model is not None
            and isinstance(language_model, Qwen2ForCausalLM)
            and not isinstance(language_model, GenerationMixin)
        ):
            # Weight/module layout is unchanged; only method resolution gains
            # the generation utilities required by recent Transformers.
            language_model.__class__ = TrackingQwen2ForCausalLM
        super().__init__(
            config,
            vision_model=vision_model,
            language_model=language_model,
        )
        if getattr(self.language_model, "generation_config", None) is None:
            self.language_model.generation_config = GenerationConfig.from_model_config(
                self.language_model.config
            )
        hidden_size = config.text_config.hidden_size
        self.memory_encoder = MemoryTokenEncoder(
            dim=hidden_size,
            num_slots=config.memory_num_slots,
            num_queries=config.memory_resampler_num_queries,
            output_num_queries=config.memory_tokens_per_slot,
            num_time_buckets=config.memory_num_time_buckets,
            num_heads=config.memory_num_heads,
            resampler_layers=config.memory_resampler_layers,
            ffn_dim=config.memory_ffn_dim,
            dropout=config.memory_dropout,
            mixer_version=config.memory_mixer_version,
            current_num_queries=config.memory_current_num_queries,
            language_gate_init=config.memory_language_gate_init,
            current_static_score_lambda_init=(
                config.memory_current_static_score_lambda_init
            ),
            current_dynamic_relevance_lambda_init=(
                config.memory_current_dynamic_relevance_lambda_init
            ),
            cross_cross_ffn_dim=config.memory_cross_cross_ffn_dim,
            cross_cross_residual_gate_init=(
                config.memory_cross_cross_residual_gate_init
            ),
            cross_score_lambda_init=config.memory_cross_score_lambda_init,
            residual_current_residual_gate_init=(
                config.memory_residual_current_residual_gate_init
            ),
            residual_score_lambda_init=config.memory_residual_score_lambda_init,
            residual_score_lambda_max=config.memory_residual_score_lambda_max,
            readout_readout_ffn_dim=config.memory_readout_readout_ffn_dim,
            readout_score_lambda_init=config.memory_readout_score_lambda_init,
            readout_score_lambda_max=config.memory_readout_score_lambda_max,
            temporal_score_std_floor=config.memory_temporal_score_std_floor,
            temporal_score_clip=config.memory_temporal_score_clip,
            temporal_front_residual_gate=(config.memory_temporal_front_residual_gate),
            temporal_additive_score_residual_scale=(
                config.memory_temporal_additive_score_residual_scale
            ),
            temporal_temporal_layers=config.memory_temporal_temporal_layers,
            temporal_late_bridge_residual_gate_init=(
                config.memory_temporal_late_bridge_residual_gate_init
            ),
            temporal_late_bridge_residual_gate_max=(
                config.memory_temporal_late_bridge_residual_gate_max
            ),
            temporal_late_bridge_max_score_prior_ratio=(
                config.memory_temporal_late_bridge_max_score_prior_ratio
            ),
            patch_patch_gate_hidden_dim=(config.memory_patch_patch_gate_hidden_dim),
            patch_patch_gate_init=config.memory_patch_patch_gate_init,
            patch_patch_fusion_mode=(config.memory_patch_patch_fusion_mode),
            region_region_bias_clip=config.memory_region_region_bias_clip,
            region_region_bias_scale=config.memory_region_region_bias_scale,
            region_gate_projection_dim=config.memory_region_gate_projection_dim,
            region_gate_hidden_dim=config.memory_region_gate_hidden_dim,
            region_gate_structural_embedding_dim=(
                config.memory_region_gate_structural_embedding_dim
            ),
            region_gate_temperature=config.memory_region_gate_temperature,
        )
        if config.llm_memory_score_bias_enabled:
            self.memory_encoder.llm_memory_score_bias = SparseLLMMemoryScoreBias(
                config.llm_memory_score_bias_layers,
                score_clip=config.memory_temporal_score_clip,
                per_layer_prior_ratio=(
                    config.llm_memory_score_bias_per_layer_prior_ratio
                ),
            )
            self._install_sparse_llm_score_bias()
        self.bbox_head = ContinuousBBoxHead(hidden_size)
        self.heatmap_decoder = (
            TargetHeatmapDecoder(hidden_size, config.heatmap_hidden_dim)
            if config.heatmap_enabled
            else None
        )
        # The tokenizer already owns an independent TRACK_QUERY vocabulary row.
        # Optimizing a single row of the tied embedding matrix would still make
        # DDP communicate and AdamW allocate state for the complete vocabulary.
        # This zero-initialized residual is an equivalent input-side parameter
        # with only ``hidden_size`` values and leaves the tied vocabulary frozen.
        self.track_query_residual = nn.Parameter(torch.zeros(hidden_size))

    def _require_tokenizer_alignment_before_lora(self) -> None:
        if not getattr(self, "_tracking_tokenizer_aligned", False):
            raise RuntimeError(
                "call processor.add_special_tokens(model) before creating "
                "TrackingAnything LoRA adapters"
            )

    def wrap_backbone_lora(
        self,
        r=128,
        lora_alpha=256,
        lora_dropout=0.05,
    ):
        self._require_tokenizer_alignment_before_lora()
        return super().wrap_backbone_lora(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )

    def wrap_llm_lora(
        self,
        r=128,
        lora_alpha=256,
        lora_dropout=0.05,
    ):
        self._require_tokenizer_alignment_before_lora()
        result = super().wrap_llm_lora(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )
        # PEFT changes the outer language-model wrapper but preserves the
        # underlying attention objects. Re-run the idempotent check so future
        # PEFT versions cannot silently drop the sparse-bias hook.
        self._install_sparse_llm_score_bias()
        return result

    def set_vision_attention_backend(self, backend: str) -> None:
        """Switch MoonViT's weight-compatible attention kernel in-place."""

        if backend not in ("flash_attention_2", "sdpa", "eager"):
            raise ValueError(f"unsupported MoonViT attention backend: {backend}")
        for block in self.vision_model.encoder.blocks:
            block.attn_implementation = backend
        self.vision_model.config._attn_implementation = backend
        self.config.vision_config._attn_implementation = backend

    def _decoder(self) -> nn.Module:
        if self.use_llm_lora:
            return self.language_model.model.model
        return self.language_model.model

    def _llm_score_bias_controller(
        self,
    ) -> Optional[SparseLLMMemoryScoreBias]:
        controller = getattr(
            self.memory_encoder,
            "llm_memory_score_bias",
            None,
        )
        if controller is None:
            return None
        if not isinstance(controller, SparseLLMMemoryScoreBias):
            raise TypeError("invalid LLM memory score-bias controller")
        return controller

    def _install_sparse_llm_score_bias(self) -> None:
        controller = self._llm_score_bias_controller()
        if controller is None:
            return
        decoder = self._decoder()
        layers = getattr(decoder, "layers", None)
        if layers is None:
            raise TypeError("Decoder bias requires a Qwen decoder with explicit layers")
        for layer_index in controller.layer_indices:
            if layer_index >= len(layers):
                raise ValueError("Decoder bias score-bias layer index is out of range")
            attention = layers[layer_index].self_attn
            already_patched = bool(
                getattr(attention, "_tracking_score_bias_patched", False)
            )
            if already_patched:
                existing = int(attention._tracking_score_bias_layer_index)
                if existing != layer_index:
                    raise RuntimeError("Decoder bias attention patch layer drifted")
                continue
            # weakref prevents the controller from being registered repeatedly
            # below each Qwen attention module and preserves all original state
            # dict / LoRA target names.
            object.__setattr__(
                attention,
                "_tracking_score_bias_controller_ref",
                weakref.ref(controller),
            )
            object.__setattr__(
                attention,
                "_tracking_score_bias_layer_index",
                int(layer_index),
            )
            object.__setattr__(
                attention,
                "_tracking_score_bias_patched",
                True,
            )
            attention.forward = types.MethodType(
                _score_biased_qwen_attention_forward,
                attention,
            )

    def _prepare_sparse_llm_score_bias_context(
        self,
        *,
        input_ids: torch.Tensor,
        memory_token_mask: Optional[torch.Tensor],
        memory_scores: torch.Tensor,
        memory_slot_valid_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        controller = self._llm_score_bias_controller()
        if controller is None:
            return {}
        if memory_token_mask is None:
            token_id = self.config.memory_context_token_id
            if token_id is None:
                raise ValueError("memory context token id is not configured")
            memory_token_mask = input_ids.eq(int(token_id))
        else:
            memory_token_mask = memory_token_mask.to(
                device=input_ids.device,
                dtype=torch.bool,
            )
        if memory_token_mask.shape != input_ids.shape:
            raise ValueError("memory_token_mask shape drifted")
        normalized_z = normalized_log_memory_scores(
            memory_scores.to(input_ids.device),
            memory_slot_valid_mask.to(input_ids.device),
            std_floor=self.config.memory_temporal_score_std_floor,
            clip_value=self.config.memory_temporal_score_clip,
        )
        token_z = normalized_z.repeat_interleave(
            self.config.memory_tokens_per_slot,
            dim=1,
        )
        key_score_z = torch.zeros(
            input_ids.shape,
            device=input_ids.device,
            dtype=torch.float32,
        )
        for batch_index in range(input_ids.shape[0]):
            positions = memory_token_mask[batch_index].nonzero(as_tuple=False).flatten()
            if positions.numel() != self.config.memory_token_count:
                raise ValueError(
                    "LLM score bias received an unexpected number of physical "
                    "memory positions"
                )
            key_score_z[batch_index, positions] = token_z[batch_index]
        memory_end_id = self.config.memory_end_token_id
        if memory_end_id is None:
            raise ValueError("memory end token id is not configured")
        memory_end_mask = input_ids.eq(int(memory_end_id))
        if not torch.all(memory_end_mask.sum(dim=1).eq(1)):
            raise ValueError("each sample must contain one <MEM_END>")
        memory_end_positions = memory_end_mask.float().argmax(dim=1).long()
        controller.set_runtime_context(
            key_score_z,
            memory_end_positions,
        )
        return {
            "llm_score_bias_normalized_score_z": normalized_z,
            **controller.diagnostics(),
        }

    def _encode_current_images(
        self,
        pixel_values: torch.Tensor,
        image_grid_hws: torch.Tensor,
        batch_size: int,
    ) -> List[torch.Tensor]:
        if image_grid_hws is None or len(image_grid_hws) != batch_size:
            raise ValueError(
                "TrackingAnything expects exactly one current image per sample"
            )
        features = self.extract_feature(pixel_values, image_grid_hws)
        if len(features) != batch_size:
            raise RuntimeError("MoonViT current-image output count mismatch")
        return [self.mlp1(item) for item in features]

    @staticmethod
    def _pad_feature_sequences(
        features: Sequence[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pad variable current-image grids without changing their features."""

        if not features:
            raise ValueError("cannot pad an empty feature list")
        dim = int(features[0].shape[-1])
        if any(item.ndim != 2 or item.shape[-1] != dim for item in features):
            raise ValueError("current-image features must all have shape [P, D]")
        max_length = max(int(item.shape[0]) for item in features)
        if max_length <= 0:
            raise ValueError("every current image must yield at least one token")
        output = features[0].new_zeros(len(features), max_length, dim)
        valid = torch.zeros(
            len(features),
            max_length,
            device=features[0].device,
            dtype=torch.bool,
        )
        for index, item in enumerate(features):
            length = int(item.shape[0])
            output[index, :length] = item
            valid[index, :length] = True
        return output, valid

    def _encode_memory_images(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
        memory_pixel_values: Optional[torch.Tensor],
        memory_grid_hws: Optional[torch.Tensor],
        memory_batch_slot: Optional[torch.Tensor],
        memory_region_coverage: torch.Tensor,
        memory_relative_frame_gaps: torch.Tensor,
        memory_scores: torch.Tensor,
        memory_slot_valid_mask: torch.Tensor,
        current_visual_tokens: torch.Tensor,
        current_token_valid_mask: torch.Tensor,
        language_tokens: torch.Tensor,
        language_token_mask: torch.Tensor,
        memory_gate_blend: Optional[float | torch.Tensor],
        return_diagnostics: bool,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        slots = self.config.memory_num_slots
        expected_patches = memory_region_coverage.shape[-1]
        projected = torch.zeros(
            batch_size,
            slots,
            expected_patches,
            self.config.text_config.hidden_size,
            device=device,
            dtype=dtype,
        )
        valid = memory_slot_valid_mask.to(device=device, dtype=torch.bool)
        valid_count = int(valid.sum().item())

        if valid_count:
            if (
                memory_pixel_values is None
                or memory_grid_hws is None
                or memory_batch_slot is None
            ):
                raise ValueError(
                    "valid memories require pixel values, grids, and batch-slot ids"
                )
            if len(memory_grid_hws) != valid_count:
                raise ValueError("one memory grid is required for each valid slot")
            assignments = memory_batch_slot.to(device=device, dtype=torch.long)
            if assignments.shape != (valid_count, 2):
                raise ValueError("memory_batch_slot must have shape [V, 2]")

            visual_features = self.extract_feature(memory_pixel_values, memory_grid_hws)
            if len(visual_features) != valid_count:
                raise RuntimeError("MoonViT memory output count mismatch")
            for feature, assignment in zip(visual_features, assignments):
                batch_index, slot_index = assignment.tolist()
                if not (
                    0 <= batch_index < batch_size
                    and 0 <= slot_index < slots
                    and valid[batch_index, slot_index]
                ):
                    raise ValueError("invalid or duplicate memory batch-slot id")
                encoded = self.mlp1(feature).to(device=device, dtype=dtype)
                if encoded.shape[0] != expected_patches:
                    raise ValueError(
                        "memory crops must yield a fixed projected grid; "
                        f"expected {expected_patches}, got {encoded.shape[0]}"
                    )
                projected[batch_index, slot_index] = encoded
        elif memory_batch_slot is not None and memory_batch_slot.numel():
            raise ValueError("memory_batch_slot is non-empty but every slot is invalid")

        return self.memory_encoder(
            projected_visual_tokens=projected,
            region_coverage=memory_region_coverage,
            relative_frame_gaps=memory_relative_frame_gaps,
            memory_scores=memory_scores,
            slot_valid_mask=valid,
            patch_valid_mask=valid[:, :, None].expand(-1, -1, expected_patches),
            current_visual_tokens=current_visual_tokens,
            current_token_valid_mask=current_token_valid_mask,
            language_tokens=language_tokens,
            language_token_mask=language_token_mask,
            memory_gate_blend=memory_gate_blend,
            return_diagnostics=return_diagnostics,
        )

    @staticmethod
    def _scatter_per_sample(
        embeddings: torch.Tensor,
        selection_mask: torch.Tensor,
        replacements: Sequence[torch.Tensor],
        name: str,
    ) -> torch.Tensor:
        output = embeddings.clone()
        for batch_index, replacement in enumerate(replacements):
            selected = selection_mask[batch_index]
            if int(selected.sum().item()) != replacement.shape[0]:
                raise ValueError(
                    f"{name} token mismatch for sample {batch_index}: "
                    f"prompt={int(selected.sum().item())}, "
                    f"features={replacement.shape[0]}"
                )
            output[batch_index, selected] = replacement.to(
                device=output.device, dtype=output.dtype
            )
        return output

    def _prepare_embeddings(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        image_grid_hws: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        memory_pixel_values: Optional[torch.Tensor],
        memory_grid_hws: Optional[torch.Tensor],
        memory_batch_slot: Optional[torch.Tensor],
        memory_region_coverage: torch.Tensor,
        memory_relative_frame_gaps: torch.Tensor,
        memory_scores: torch.Tensor,
        memory_slot_valid_mask: torch.Tensor,
        memory_token_mask: Optional[torch.Tensor],
        language_token_mask: Optional[torch.Tensor],
        memory_gate_blend: Optional[float | torch.Tensor],
        return_memory_diagnostics: bool,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Dict[str, torch.Tensor],
        torch.Tensor,
    ]:
        batch_size, sequence_length = input_ids.shape
        embeddings = self.language_model.get_input_embeddings()(input_ids)
        track_query_token_id = self.config.track_query_token_id
        if track_query_token_id is None:
            raise ValueError("config.track_query_token_id must be set")
        track_query_positions = input_ids.eq(int(track_query_token_id))
        if not torch.all(track_query_positions.sum(dim=1) == 1):
            raise ValueError("each sample must have exactly one track query token")
        embeddings = embeddings + (
            track_query_positions.unsqueeze(-1).to(embeddings.dtype)
            * self.track_query_residual.to(embeddings.dtype)
        )
        current_features = self._encode_current_images(
            pixel_values, image_grid_hws, batch_size
        )
        current_visual_tokens, current_token_valid_mask = self._pad_feature_sequences(
            current_features
        )
        current_token_mask = input_ids.eq(self.image_token_index)
        embeddings = self._scatter_per_sample(
            embeddings, current_token_mask, current_features, "current image"
        )
        if language_token_mask is None:
            language_token_mask = torch.zeros_like(
                input_ids,
                dtype=torch.bool,
            )
        else:
            language_token_mask = language_token_mask.to(
                device=input_ids.device,
                dtype=torch.bool,
            )
            if language_token_mask.shape != input_ids.shape:
                raise ValueError(
                    "language_token_mask must have the same shape as input_ids"
                )

        memory_tokens, diagnostics = self._encode_memory_images(
            batch_size=batch_size,
            dtype=embeddings.dtype,
            device=embeddings.device,
            memory_pixel_values=memory_pixel_values,
            memory_grid_hws=memory_grid_hws,
            memory_batch_slot=memory_batch_slot,
            memory_region_coverage=memory_region_coverage,
            memory_relative_frame_gaps=memory_relative_frame_gaps,
            memory_scores=memory_scores,
            memory_slot_valid_mask=memory_slot_valid_mask,
            current_visual_tokens=current_visual_tokens,
            current_token_valid_mask=current_token_valid_mask,
            language_tokens=embeddings,
            language_token_mask=language_token_mask,
            memory_gate_blend=memory_gate_blend,
            return_diagnostics=return_memory_diagnostics,
        )
        # Temporal attention late fusion must happen before the decoder.  Injecting it into a
        # post-LLM TRACK_QUERY hidden state would affect the continuous heads
        # but could not affect answer tokens that have already been computed.
        track_embedding = embeddings[track_query_positions].reshape(
            batch_size,
            -1,
        )
        effective_memory_scores = diagnostics.get(
            "effective_memory_scores", memory_scores
        )
        bridged_track, bridge_diagnostics = (
            self.memory_encoder.apply_late_memory_bridge(
                track_embedding,
                memory_tokens,
                memory_slot_valid_mask,
                effective_memory_scores,
                return_diagnostics=return_memory_diagnostics,
            )
        )
        bridge_delta = bridged_track - track_embedding
        embeddings = embeddings + (
            track_query_positions.unsqueeze(-1).to(embeddings.dtype)
            * bridge_delta[:, None, :].to(embeddings.dtype)
        )
        if return_memory_diagnostics:
            diagnostics.update(bridge_diagnostics)
        if memory_token_mask is None:
            token_id = self.config.memory_context_token_id
            if token_id is None:
                raise ValueError(
                    "pass memory_token_mask or set memory_context_token_id"
                )
            memory_token_mask = input_ids.eq(token_id)
        memory_token_mask = memory_token_mask.to(
            device=input_ids.device, dtype=torch.bool
        )
        replacements = [memory_tokens[index] for index in range(batch_size)]
        embeddings = self._scatter_per_sample(
            embeddings, memory_token_mask, replacements, "memory"
        )

        memory_token_valid = memory_slot_valid_mask.to(
            input_ids.device, torch.bool
        ).repeat_interleave(self.config.memory_tokens_per_slot, dim=1)
        key_valid = (
            attention_mask.to(torch.bool)
            if attention_mask is not None
            else torch.ones(
                batch_size,
                sequence_length,
                device=input_ids.device,
                dtype=torch.bool,
            )
        )
        for batch_index in range(batch_size):
            positions = memory_token_mask[batch_index].nonzero(as_tuple=False).flatten()
            if len(positions) != self.config.memory_token_count:
                raise ValueError(
                    f"sample {batch_index} must contain exactly "
                    f"{self.config.memory_token_count} memory placeholders"
                )
            key_valid[batch_index, positions] = memory_token_valid[batch_index]

        return (
            embeddings,
            key_valid,
            memory_tokens,
            diagnostics,
            current_token_mask,
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        image_grid_hws: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        loss_weight: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        memory_pixel_values: Optional[torch.Tensor] = None,
        memory_grid_hws: Optional[torch.Tensor] = None,
        memory_batch_slot: Optional[torch.Tensor] = None,
        memory_region_coverage: Optional[torch.Tensor] = None,
        memory_relative_frame_gaps: Optional[torch.Tensor] = None,
        memory_scores: Optional[torch.Tensor] = None,
        memory_slot_valid_mask: Optional[torch.Tensor] = None,
        memory_token_mask: Optional[torch.Tensor] = None,
        language_token_mask: Optional[torch.Tensor] = None,
        track_query_mask: Optional[torch.Tensor] = None,
        target_boxes_xyxy: Optional[torch.Tensor] = None,
        target_presence: Optional[torch.Tensor] = None,
        memory_gate_labels: Optional[torch.Tensor] = None,
        memory_reject_labels: Optional[torch.Tensor] = None,
        memory_gate_blend: Optional[float | torch.Tensor] = None,
        return_logits: bool = False,
        return_memory_diagnostics: bool = False,
        return_aux_features: bool = False,
        return_heatmap: bool = False,
        **unused,
    ) -> Union[TrackingAnythingOutput, Tuple]:
        del loss_weight, unused
        batch_size = input_ids.shape[0]
        slots = self.config.memory_num_slots
        projected_grid = self.config.memory_crop_size // (
            self.config.vision_config.patch_size
            * self.config.vision_config.merge_kernel_size[0]
        )
        projected_patches = projected_grid * projected_grid
        device = input_ids.device

        if memory_slot_valid_mask is None:
            memory_slot_valid_mask = torch.zeros(
                batch_size, slots, dtype=torch.bool, device=device
            )
        if memory_region_coverage is None:
            memory_region_coverage = torch.zeros(
                batch_size,
                slots,
                projected_patches,
                dtype=torch.float32,
                device=device,
            )
        if memory_relative_frame_gaps is None:
            memory_relative_frame_gaps = torch.zeros(
                batch_size, slots, dtype=torch.long, device=device
            )
        if memory_scores is None:
            memory_scores = memory_slot_valid_mask.to(torch.float32)

        need_memory_diagnostics = bool(return_memory_diagnostics) or (
            memory_reject_labels is not None
            and float(getattr(self.config, "memory_reject_loss_weight", 0.0)) > 0.0
        )
        (
            input_embeddings,
            key_valid_mask,
            memory_tokens,
            memory_diagnostics,
            current_token_mask,
        ) = self._prepare_embeddings(
            pixel_values=pixel_values,
            input_ids=input_ids,
            image_grid_hws=image_grid_hws,
            attention_mask=attention_mask,
            memory_pixel_values=memory_pixel_values,
            memory_grid_hws=memory_grid_hws,
            memory_batch_slot=memory_batch_slot,
            memory_region_coverage=memory_region_coverage,
            memory_relative_frame_gaps=memory_relative_frame_gaps,
            memory_scores=memory_scores,
            memory_slot_valid_mask=memory_slot_valid_mask,
            memory_token_mask=memory_token_mask,
            language_token_mask=language_token_mask,
            memory_gate_blend=memory_gate_blend,
            return_memory_diagnostics=need_memory_diagnostics,
        )
        llm_bias_diagnostics = self._prepare_sparse_llm_score_bias_context(
            input_ids=input_ids,
            memory_token_mask=memory_token_mask,
            memory_scores=memory_scores,
            memory_slot_valid_mask=memory_slot_valid_mask,
        )
        if return_memory_diagnostics:
            memory_diagnostics.update(llm_bias_diagnostics)

        decoder = self._decoder()
        original_length = input_ids.shape[1]
        mtp_targets = None
        mtp_allowed = None
        if labels is not None and float(self.config.mtp_loss_weight) > 0:
            if bool(getattr(self.config, "llm_memory_score_bias_enabled", False)):
                raise ValueError(
                    "Joint MTP is audited for Temporal attention, not sparse LLM score bias"
                )
            (
                tail_ids,
                mtp_targets,
                position_ids,
                key_valid_mask,
                mtp_allowed,
                anchors,
            ) = build_box_mtp_layout(
                input_ids, labels, key_valid_mask, position_ids, self.config
            )
            # PEFT's input-grad hook makes frozen embedding outputs leaf
            # tensors requiring grad. Clone before anchor replacement: this
            # preserves autograd (unlike detach/no_grad) without mutating a leaf.
            tail_embeddings = self.get_input_embeddings()(tail_ids).clone()
            for b, t, anchor in anchors:
                tail_embeddings[b, t] = input_embeddings[b, anchor]
            input_embeddings = torch.cat([input_embeddings, tail_embeddings], dim=1)
            attention_mask = key_valid_mask.to(torch.long)
        # The training path never needs a KV cache.  Explicitly forcing this
        # avoids retaining per-layer key/value tensors in ModelOutput.
        use_cache = (
            False
            if self.training or mtp_targets is not None
            else bool(use_cache or False)
        )
        with _temporary_llm_key_mask(decoder, key_valid_mask, mtp_allowed):
            outputs = decoder(
                inputs_embeds=input_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=None,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=True,
            )
        hidden_states = outputs.last_hidden_state[:, :original_length]
        mtp_loss = mtp_per_sample = mtp_counts = None
        if mtp_targets is not None:
            tail_hidden = outputs.last_hidden_state[:, original_length:]
            # Explicit same-position CE. The padding merely reuses the audited
            # per-sample reducer; there is no second shift of MTP targets.
            mtp_loss, mtp_per_sample, mtp_counts = per_sample_ar_cross_entropy(
                F.pad(tail_hidden, (0, 0, 0, 1)),
                F.pad(mtp_targets, (1, 0), value=IGNORE_INDEX),
                self.language_model.lm_head.weight,
            )

        if track_query_mask is None:
            token_id = self.config.track_query_token_id
            if token_id is None:
                raise ValueError("pass track_query_mask or set track_query_token_id")
            track_query_mask = input_ids.eq(token_id)
        track_query_mask = track_query_mask.to(device=device, dtype=torch.bool)
        if not torch.all(track_query_mask.sum(dim=1) == 1):
            raise ValueError("each sample must have exactly one track query token")
        track_features = hidden_states[track_query_mask].reshape(batch_size, -1)
        pred_cxcywh, raw_presence_logits = self.bbox_head(track_features)
        presence_enabled = float(self.config.presence_loss_weight) > 0.0
        presence_logits = raw_presence_logits if presence_enabled else None
        pred_xyxy = box_cxcywh_to_xyxy(pred_cxcywh)

        token_loss = None
        token_loss_per_sample = None
        supervised_token_count = None
        ar_presence_logits = None
        logits = None
        if labels is not None:
            (
                token_loss,
                token_loss_per_sample,
                supervised_token_count,
            ) = per_sample_ar_cross_entropy(
                hidden_states,
                labels,
                self.language_model.lm_head.weight,
            )
            ar_presence_ids = (
                self.config.box_start_token_id,
                self.config.none_token_id,
                self.config.coordinate_token_start_id,
                self.config.coordinate_token_end_id,
            )
            if all(value is not None for value in ar_presence_ids):
                ar_presence_logits = ar_presence_margin_from_teacher_forcing(
                    hidden_states,
                    labels,
                    self.language_model.lm_head.weight,
                    box_start_token_id=int(ar_presence_ids[0]),
                    none_token_id=int(ar_presence_ids[1]),
                    coordinate_token_start_id=int(ar_presence_ids[2]),
                    coordinate_token_end_id=int(ar_presence_ids[3]),
                )
            elif not presence_enabled:
                raise ValueError(
                    "AR-only presence requires box/none/coordinate token IDs"
                )
        if return_logits:
            logits = F.linear(hidden_states, self.language_model.lm_head.weight).float()

        bbox_l1_loss = None
        bbox_giou_loss = None
        bbox_l1_numerator = None
        bbox_giou_numerator = None
        presence_loss = None
        gate_loss = None
        memory_reject_loss = None
        memory_reject_slot_attention = None
        heatmap_loss = None
        heatmap_logits = None
        heatmap_grid_hws = None
        if target_presence is None and target_boxes_xyxy is not None:
            target_presence = torch.ones(batch_size, device=device, dtype=torch.float32)
        if target_presence is not None:
            target_presence = target_presence.to(device=device, dtype=pred_xyxy.dtype)
            if presence_enabled:
                presence_loss_per_sample = F.binary_cross_entropy_with_logits(
                    raw_presence_logits,
                    target_presence.to(raw_presence_logits.dtype),
                    reduction="none",
                )
                negative_weight = float(
                    getattr(
                        self.config,
                        "presence_negative_sample_weight",
                        1.0,
                    )
                )
                presence_sample_weights = torch.where(
                    target_presence > 0.5,
                    torch.ones_like(target_presence),
                    torch.full_like(target_presence, negative_weight),
                )
                presence_loss = (
                    presence_loss_per_sample * presence_sample_weights
                ).sum() / presence_sample_weights.sum().clamp_min(1.0)
        if target_boxes_xyxy is not None:
            targets_xyxy = target_boxes_xyxy.to(device=device, dtype=pred_xyxy.dtype)
            targets_cxcywh = box_xyxy_to_cxcywh(targets_xyxy)
            positive = (
                target_presence > 0.5
                if target_presence is not None
                else torch.ones(batch_size, dtype=torch.bool, device=device)
            )
            if positive.any():
                bbox_l1_elements = F.l1_loss(
                    pred_cxcywh[positive],
                    targets_cxcywh[positive],
                    reduction="none",
                )
                bbox_l1_loss = bbox_l1_elements.mean()
                bbox_giou_elements = 1.0 - paired_generalized_box_iou(
                    pred_xyxy[positive], targets_xyxy[positive]
                )
                bbox_giou_loss = bbox_giou_elements.mean()
                # Reduce in at least float32 *before* averaging: reversing a
                # rounded bf16 microbatch mean loses partition invariance.
                bbox_l1_numerator = bbox_l1_elements.float().sum() / 4
                bbox_giou_numerator = bbox_giou_elements.float().sum()
            else:
                bbox_l1_loss = pred_cxcywh.sum() * 0.0
                bbox_giou_loss = pred_xyxy.sum() * 0.0
                bbox_l1_numerator = bbox_l1_loss.float()
                bbox_giou_numerator = bbox_giou_loss.float()

        # Training-only spatial grounding.  Compute every sample's decoder
        # graph (including negatives) so a DDP rank with no positive targets
        # cannot mark the heatmap parameters unused.  Only present targets
        # contribute to the KL supervision.
        if self.heatmap_decoder is not None and (labels is not None or return_heatmap):
            merge_h, merge_w = (
                int(value) for value in self.config.vision_config.merge_kernel_size
            )
            if image_grid_hws is None or image_grid_hws.shape != (batch_size, 2):
                raise ValueError("heatmap decoding requires one image grid per sample")
            per_sample_logits = []
            per_sample_grids = []
            positive_losses = []
            positive_mask = (
                target_presence > 0.5
                if target_presence is not None
                else torch.zeros(batch_size, dtype=torch.bool, device=device)
            )
            for sample_index in range(batch_size):
                raw_h, raw_w = (
                    int(value) for value in image_grid_hws[sample_index].tolist()
                )
                if raw_h % merge_h or raw_w % merge_w:
                    raise ValueError("current image grid is not merge-kernel aligned")
                grid_hw = (raw_h // merge_h, raw_w // merge_w)
                image_hidden = hidden_states[
                    sample_index, current_token_mask[sample_index]
                ]
                logits_i = self.heatmap_decoder(
                    image_hidden,
                    track_features[sample_index],
                    grid_hw,
                )
                per_sample_logits.append(logits_i)
                per_sample_grids.append(grid_hw)
                if bool(positive_mask[sample_index]):
                    if target_boxes_xyxy is None:
                        raise ValueError("positive heatmap supervision requires boxes")
                    positive_losses.append(
                        normalized_gaussian_heatmap_kl(
                            logits_i,
                            target_boxes_xyxy[sample_index].to(logits_i.device),
                            grid_hw,
                            sigma_divisor=self.config.heatmap_sigma_divisor,
                            min_sigma_cells=self.config.heatmap_min_sigma_cells,
                        )
                    )
            heatmap_loss = (
                torch.stack(positive_losses).mean()
                if positive_losses
                else sum(value.sum() for value in per_sample_logits) * 0.0
            )
            if return_heatmap:
                heatmap_logits = tuple(
                    value.reshape(*grid_hw)
                    for value, grid_hw in zip(per_sample_logits, per_sample_grids)
                )
                heatmap_grid_hws = torch.tensor(
                    per_sample_grids, device=device, dtype=torch.int32
                )

        gate_scores = memory_diagnostics.get("memory_gate_scores")
        effective_memory_scores = memory_diagnostics.get("effective_memory_scores")
        if memory_gate_labels is not None:
            if gate_scores is None:
                raise ValueError(
                    "memory_gate_labels require the Dynamic gating dynamic gate"
                )
            gate_logits = memory_diagnostics["memory_gate_logits"]
            gate_labels = memory_gate_labels.to(device=device, dtype=torch.float32)
            if gate_labels.shape != gate_scores.shape:
                raise ValueError("memory_gate_labels must have shape [B,M]")
            supervised = gate_labels.ge(0.0) & memory_slot_valid_mask.to(
                device=device, dtype=torch.bool
            )
            positive_gate = supervised & gate_labels.ge(0.5)
            negative_gate = supervised & gate_labels.lt(0.5)
            class_terms = []
            if positive_gate.any():
                class_terms.append(
                    F.binary_cross_entropy_with_logits(
                        gate_logits[positive_gate].float(),
                        torch.ones_like(gate_logits[positive_gate]).float(),
                        reduction="mean",
                    )
                )
            if negative_gate.any():
                class_terms.append(
                    F.binary_cross_entropy_with_logits(
                        gate_logits[negative_gate].float(),
                        torch.zeros_like(gate_logits[negative_gate]).float(),
                        reduction="mean",
                    )
                )
            if class_terms:
                gate_loss = sum(class_terms) / len(class_terms)
            else:
                gate_loss = gate_logits.sum() * 0.0

        if memory_reject_labels is not None:
            attention = memory_diagnostics.get("late_bridge_attention_probabilities")
            if attention is None:
                raise ValueError(
                    "memory_reject_labels require Temporal attention Late Memory Bridge diagnostics"
                )
            # [B,H,1,48] -> [B,6], without attention-dropout noise.
            memory_reject_slot_attention = (
                attention.float()
                .reshape(
                    batch_size,
                    attention.shape[1],
                    slots,
                    self.config.memory_tokens_per_slot,
                )
                .sum(dim=-1)
                .mean(dim=1)
            )
            reject_labels = memory_reject_labels.to(device=device, dtype=torch.float32)
            if reject_labels.shape != (batch_size, slots):
                raise ValueError("memory_reject_labels must have shape [B,M]")
            valid = memory_slot_valid_mask.to(device=device, dtype=torch.bool)
            pair_losses = []
            margin = float(self.config.memory_reject_margin)
            for batch_index in range(batch_size):
                positive = valid[batch_index] & reject_labels[batch_index].ge(0.5)
                negative = valid[batch_index] & reject_labels[batch_index].eq(0.0)
                if positive.any() and negative.any():
                    log_positive = torch.log(
                        memory_reject_slot_attention[batch_index, positive] + 1e-8
                    )
                    log_negative = torch.log(
                        memory_reject_slot_attention[batch_index, negative] + 1e-8
                    )
                    pair_losses.append(
                        F.relu(
                            margin - log_positive[:, None] + log_negative[None, :]
                        ).mean()
                    )
            memory_reject_loss = (
                torch.stack(pair_losses).mean()
                if pair_losses
                else attention.sum() * 0.0
            )

        loss_numerators, loss_denominators = {}, {}
        if token_loss is not None:
            loss_numerators["token_loss"] = (
                token_loss_per_sample.sum() + token_loss * 0.0
            )
            loss_denominators["token_loss"] = (
                supervised_token_count.gt(0).sum().detach()
            )
        if mtp_loss is not None:
            loss_numerators["mtp_loss"] = mtp_per_sample.sum()
            loss_denominators["mtp_loss"] = mtp_counts.gt(0).sum().detach()
        if bbox_l1_loss is not None:
            positive_count = target_presence.gt(0.5).sum().detach()
            for name, numerator in (
                ("bbox_l1_loss", bbox_l1_numerator),
                ("bbox_giou_loss", bbox_giou_numerator),
            ):
                loss_numerators[name] = numerator
                loss_denominators[name] = positive_count
        if presence_loss is not None:
            normalization_weights = torch.where(
                target_presence > 0.5,
                torch.ones_like(presence_loss_per_sample),
                torch.full_like(presence_loss_per_sample, negative_weight),
            )
            loss_numerators["presence_loss"] = (
                presence_loss_per_sample * normalization_weights
            ).sum()
            loss_denominators["presence_loss"] = normalization_weights.sum().detach()

        total_loss = None
        weighted_terms = []
        for value, weight in (
            (token_loss, self.config.token_loss_weight),
            (mtp_loss, self.config.mtp_loss_weight),
            (bbox_l1_loss, self.config.bbox_l1_loss_weight),
            (bbox_giou_loss, self.config.bbox_giou_loss_weight),
            (presence_loss, self.config.presence_loss_weight),
            (gate_loss, self.config.gate_loss_weight),
            (
                memory_reject_loss,
                getattr(self.config, "memory_reject_loss_weight", 0.0),
            ),
            (heatmap_loss, getattr(self.config, "heatmap_loss_weight", 0.0)),
        ):
            if value is not None:
                weighted_terms.append(weight * value)
        if weighted_terms:
            total_loss = sum(weighted_terms)

        current_hidden = None
        if return_aux_features:
            current_hidden = tuple(
                hidden_states[index, current_token_mask[index]]
                for index in range(batch_size)
            )
        result = TrackingAnythingOutput(
            loss=total_loss,
            token_loss=token_loss,
            mtp_loss=mtp_loss,
            mtp_loss_per_sample=mtp_per_sample,
            mtp_supervised_token_count=mtp_counts,
            token_loss_per_sample=token_loss_per_sample,
            supervised_token_count=supervised_token_count,
            bbox_l1_loss=bbox_l1_loss,
            bbox_giou_loss=bbox_giou_loss,
            presence_loss=presence_loss,
            loss_numerators=loss_numerators or None,
            loss_denominators=loss_denominators or None,
            gate_loss=gate_loss,
            memory_reject_loss=memory_reject_loss,
            memory_reject_slot_attention=memory_reject_slot_attention,
            heatmap_loss=heatmap_loss,
            heatmap_logits=heatmap_logits,
            heatmap_grid_hws=heatmap_grid_hws,
            memory_gate_scores=gate_scores,
            effective_memory_scores=effective_memory_scores,
            logits=logits,
            pred_boxes_cxcywh=pred_cxcywh,
            pred_boxes_xyxy=pred_xyxy,
            presence_logits=presence_logits,
            ar_presence_logits=ar_presence_logits,
            last_hidden_state=(hidden_states if return_aux_features else None),
            current_image_hidden_states=current_hidden,
            memory_tokens=(memory_tokens if return_aux_features else None),
            memory_token_valid_mask=(
                memory_slot_valid_mask.repeat_interleave(
                    self.config.memory_tokens_per_slot, dim=1
                )
                if return_aux_features
                else None
            ),
            memory_diagnostics=(
                memory_diagnostics if return_memory_diagnostics else None
            ),
            llm_attentions=(
                outputs.attentions
                if return_aux_features and output_attentions
                else None
            ),
            llm_hidden_states=(
                outputs.hidden_states
                if return_aux_features and output_hidden_states
                else None
            ),
            past_key_values=(
                outputs.past_key_values if return_aux_features and use_cache else None
            ),
        )
        if return_dict is False:
            return result.to_tuple()
        return result

    @torch.no_grad()
    def _generate_tracking(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        image_grid_hws: Optional[torch.Tensor] = None,
        generation_config=None,
        memory_pixel_values: Optional[torch.Tensor] = None,
        memory_grid_hws: Optional[torch.Tensor] = None,
        memory_batch_slot: Optional[torch.Tensor] = None,
        memory_region_coverage: Optional[torch.Tensor] = None,
        memory_relative_frame_gaps: Optional[torch.Tensor] = None,
        memory_scores: Optional[torch.Tensor] = None,
        memory_slot_valid_mask: Optional[torch.Tensor] = None,
        memory_token_mask: Optional[torch.Tensor] = None,
        language_token_mask: Optional[torch.Tensor] = None,
        memory_gate_blend: Optional[float | torch.Tensor] = None,
        return_memory_diagnostics: bool = False,
        **generate_kwargs,
    ) -> torch.LongTensor:
        """Shared visual preparation for AR and native six-token hybrid decoding."""

        batch_size = input_ids.shape[0]
        slots = self.config.memory_num_slots
        device = input_ids.device
        projected_grid = self.config.memory_crop_size // (
            self.config.vision_config.patch_size
            * self.config.vision_config.merge_kernel_size[0]
        )
        projected_patches = projected_grid * projected_grid
        if memory_slot_valid_mask is None:
            memory_slot_valid_mask = torch.zeros(
                batch_size, slots, dtype=torch.bool, device=device
            )
        if memory_region_coverage is None:
            memory_region_coverage = torch.zeros(
                batch_size,
                slots,
                projected_patches,
                dtype=torch.float32,
                device=device,
            )
        if memory_relative_frame_gaps is None:
            memory_relative_frame_gaps = torch.zeros(
                batch_size, slots, dtype=torch.long, device=device
            )
        if memory_scores is None:
            memory_scores = memory_slot_valid_mask.to(torch.float32)

        input_embeddings, key_valid_mask, _, _, _ = self._prepare_embeddings(
            pixel_values=pixel_values,
            input_ids=input_ids,
            image_grid_hws=image_grid_hws,
            attention_mask=attention_mask,
            memory_pixel_values=memory_pixel_values,
            memory_grid_hws=memory_grid_hws,
            memory_batch_slot=memory_batch_slot,
            memory_region_coverage=memory_region_coverage,
            memory_relative_frame_gaps=memory_relative_frame_gaps,
            memory_scores=memory_scores,
            memory_slot_valid_mask=memory_slot_valid_mask,
            memory_token_mask=memory_token_mask,
            language_token_mask=language_token_mask,
            memory_gate_blend=memory_gate_blend,
            return_memory_diagnostics=return_memory_diagnostics,
        )
        self._prepare_sparse_llm_score_bias_context(
            input_ids=input_ids,
            memory_token_mask=memory_token_mask,
            memory_scores=memory_scores,
            memory_slot_valid_mask=memory_slot_valid_mask,
        )
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        generate_kwargs.setdefault("use_cache", True)
        decoder = self._decoder()
        with _temporary_llm_key_mask(decoder, key_valid_mask):
            if generate_kwargs.pop("generation_mode", "slow") == "hybrid":
                from .hybrid_decoding import generate_box_hybrid

                return generate_box_hybrid(
                    self,
                    input_ids,
                    input_embeddings,
                    key_valid_mask,
                    **generate_kwargs,
                )
            return self.language_model.generate(
                inputs_embeds=input_embeddings,
                attention_mask=attention_mask,
                generation_config=generation_config,
                **generate_kwargs,
            )

    @torch.no_grad()
    def generate_ar(self, *args, **kwargs) -> torch.LongTensor:
        """Standard greedy/autoregressive decoding; no MTP blocks."""
        if kwargs.pop("generation_mode", "slow") != "slow":
            raise ValueError("Use generate_hybrid for MTP+AR inference")
        return self._generate_tracking(*args, generation_mode="slow", **kwargs)

    @torch.no_grad()
    def generate_hybrid(self, *args, **kwargs) -> torch.LongTensor:
        """Native MTP blocks with AR fallback, preserving all memory conditioning."""
        return self._generate_tracking(*args, generation_mode="hybrid", **kwargs)

    @torch.no_grad()
    def generate(self, *args, **kwargs) -> torch.LongTensor:
        """Backward-compatible AR inference alias; hybrid is explicit."""

        return self.generate_ar(*args, **kwargs)
