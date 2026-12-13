"""Memory-aware native LocateAnything hybrid decoding (six-token blocks).

Shares upstream sampling/pattern rules; masks and cache are explicit to retain
TrackingAnything's empty-slot masking and memory/late-bridge embeddings.
"""

import torch
import torch.nn.functional as F
from eaglevl.utils.locany.generate_utils import (
    sample_tokens,
    handle_pattern,
    get_token_ids_from_config,
)


def block_mask(length, cached, device, mtp):
    total = length + (6 if mtp else 0)
    q = torch.arange(cached, total, device=device)[:, None]
    k = torch.arange(total, device=device)[None, :]
    allowed = k <= q
    if mtp:
        # Duplicate last committed token is the anchor; do NOT also read its
        # causal copy. Exactly matches build_box_mtp_layout's training mask.
        allowed[q[:, 0] >= length] = (k < length - 1) | (k >= length)
    return allowed[None, None]


@torch.no_grad()
def generate_box_hybrid(
    model,
    input_ids,
    embeddings,
    key_valid,
    *,
    max_new_tokens=64,
    do_sample=False,
    num_beams=1,
    pad_token_id=None,
    use_cache=True,
    stop_after_first_box=False,
    **kwargs,
):
    from .modeling_tracking_anything import _temporary_llm_key_mask

    if input_ids.shape[0] != 1 or do_sample or num_beams != 1 or not use_cache:
        raise ValueError(
            "Hybrid supports batch=1, deterministic sampling, cache=True only"
        )
    if kwargs:
        raise ValueError(f"Unsupported hybrid generation options: {sorted(kwargs)}")
    c = model.config
    if not c.mtp_loss_weight:
        raise ValueError("Hybrid requires an MTP-trained checkpoint")
    ids = get_token_ids_from_config(c)
    ids.update(
        default_mask_token_id=c.mtp_mask_token_id,
        null_token_id=c.mtp_null_token_id,
        im_end_token_id=c.mtp_eos_token_id,
        box_start_token_id=c.box_start_token_id,
        box_end_token_id=c.mtp_box_end_token_id,
        none_token_id=c.none_token_id,
        coord_start_token_id=c.coordinate_token_start_id,
        coord_end_token_id=c.coordinate_token_end_id,
    )
    generated = input_ids.clone()
    original = generated.shape[1]
    past = None
    use_mtp = True
    diagnostics = dict(mtp_rounds=0, ar_rounds=0, ar_fallbacks=0)
    while generated.shape[1] - original < max_new_tokens:
        length = generated.shape[1]
        cached = 0 if past is None else past[0][0].shape[2]
        if use_mtp:
            tail = generated.new_full((1, 6), c.mtp_mask_token_id)
            tail[:, 0] = generated[:, -1]
            tail_embeds = model.get_input_embeddings()(tail).clone()
            tail_embeds[:, 0] = embeddings[:, -1]
            x = torch.cat([embeddings[:, cached:], tail_embeds], dim=1)
            positions = torch.cat(
                [
                    torch.arange(cached, length, device=x.device),
                    torch.arange(length - 1, length + 5, device=x.device),
                ]
            )[None]
            valid = torch.cat([key_valid, key_valid.new_ones(1, 6)], dim=1)
        else:
            x = embeddings[:, cached:]
            positions = torch.arange(cached, length, device=x.device)[None]
            valid = key_valid
        allowed = block_mask(length, cached, x.device, use_mtp)
        with _temporary_llm_key_mask(model._decoder(), valid, allowed):
            out = model._decoder()(
                inputs_embeds=x,
                position_ids=positions,
                past_key_values=past,
                use_cache=True,
                return_dict=True,
            )
        cache = out.past_key_values
        if hasattr(cache, "to_legacy_cache"):
            cache = cache.to_legacy_cache()
        # Discard speculative mask/duplicate-anchor KVs before any fallback.
        past = tuple(tuple(v[:, :, :length, :] for v in kv) for kv in cache)
        logits = F.linear(
            out.last_hidden_state[:, -6 if use_mtp else -1 :],
            model.get_output_embeddings().weight,
        ).float()
        _, _, top1, boxes = sample_tokens(
            logits, generated, ids, generation_mode="hybrid", temperature=0
        )
        if use_mtp:
            diagnostics["mtp_rounds"] += 1
            candidate = top1[0] if (boxes[0] == 0).all() else boxes[0]
            pattern = handle_pattern(candidate, ids, "hybrid")
            tokens, kind = pattern["tokens"], pattern["type"]
        else:
            diagnostics["ar_rounds"] += 1
            token = int(top1[0, 0])
            tokens = [token]
            kind = (
                "box_end_ar"
                if token == ids["box_end_token_id"]
                else "coord_ar"
                if ids["coord_start_token_id"] <= token <= ids["coord_end_token_id"]
                or token == ids["none_token_id"]
                else "im_end"
            )
        if not tokens:
            raise RuntimeError("Native hybrid produced an empty continuation")
        tokens = tokens[: max_new_tokens - (length - original)]
        # Explicit single-target protocol: once the first box (including none)
        # closes, no further object or EOS block is needed. Disabled by default
        # to preserve the native multi-box generation contract.
        finished_box = stop_after_first_box and ids["box_end_token_id"] in tokens
        if finished_box:
            tokens = tokens[: tokens.index(ids["box_end_token_id"]) + 1]
        new = generated.new_tensor([tokens])
        generated = torch.cat([generated, new], dim=1)
        embeddings = torch.cat([embeddings, model.get_input_embeddings()(new)], dim=1)
        key_valid = torch.cat([key_valid, key_valid.new_ones(new.shape)], dim=1)
        if kind == "im_end" or finished_box:
            break
        if kind == "error_box":
            use_mtp = False
            diagnostics["ar_fallbacks"] += 1
        elif kind == "box_end_ar":
            use_mtp = True
    model.last_generation_diagnostics = diagnostics
    return generated[:, original:]
