"""Model-local 4D SDPA adaptation for the pinned MoonViT packed attention.

Keep the upstream weights, RoPE and block mask semantics. Add the missing batch
dimension so PyTorch may dispatch fused kernels without modifying vendored code.
"""

from types import MethodType

import torch
import torch.nn.functional as F
from eaglevl.model.moon_vit.modeling_vit import apply_rope


def packed_sdpa(q, k, v, cu_seqlens):
    length = q.shape[0]
    positions = torch.arange(length, device=q.device)
    segments = torch.bucketize(positions, cu_seqlens[1:-1].to(q.device), right=True)
    allowed = (segments[:, None] == segments[None, :])[None, None]
    inputs = [tensor.transpose(0, 1).unsqueeze(0) for tensor in (q, k, v)]
    output = F.scaled_dot_product_attention(*inputs, attn_mask=allowed, dropout_p=0.0)
    return output.squeeze(0).transpose(0, 1).reshape(length, -1)


def _attention(self, x, cu_seqlens, rope_freqs_cis=None):
    qkv = self.wqkv(x).view(
        *x.shape[:-1], 3, self.num_heads, self.hidden_size_per_attention_head
    )
    q, k, v = torch.unbind(qkv, dim=-3)
    q, k = apply_rope(q, k, rope_freqs_cis)
    return self.wo(packed_sdpa(q, k, v, cu_seqlens))


def enable_fused_sdpa(vision_model):
    for block in vision_model.encoder.blocks:
        if block.attn_implementation != "sdpa":
            raise ValueError("Fused vision SDPA requires the sdpa vision backend")
    for block in vision_model.encoder.blocks:
        block.attention_qkvpacked = MethodType(_attention, block)


def segmented_sdpa(q, k, v, boundaries):
    """Batch equal-length images; never allocate a cross-image attention mask.

    Boundaries are host integers computed once per encoder call, so slicing does
    not synchronize the GPU in every layer. Each image keeps its own RoPE and
    attention domain. Fused kernels may introduce ordinary rounding differences.
    """
    if not boundaries or boundaries[-1] != q.shape[0]:
        raise ValueError("Image boundaries must cover all attention tokens")
    groups = {}
    for start, end in zip(boundaries, boundaries[1:]):
        groups.setdefault(end - start, []).append((start, end))
    outputs = {}
    for spans in groups.values():
        inputs = [
            torch.stack([tensor[start:end].transpose(0, 1) for start, end in spans])
            for tensor in (q, k, v)
        ]
        attended = F.scaled_dot_product_attention(*inputs, dropout_p=0.0)
        for index, (start, end) in enumerate(spans):
            outputs[start] = attended[index].transpose(0, 1).reshape(end - start, -1)
    return torch.cat([outputs[start] for start in boundaries[:-1]], dim=0)


def _segmented_attention(self, x, boundaries, rope_freqs_cis=None):
    qkv = self.wqkv(x).view(
        *x.shape[:-1], 3, self.num_heads, self.hidden_size_per_attention_head
    )
    q, k, v = torch.unbind(qkv, dim=-3)
    q, k = apply_rope(q, k, rope_freqs_cis)
    return self.wo(segmented_sdpa(q, k, v, boundaries))


def _segmented_encoder(self, hidden_states, grid_hws):
    if self.training:
        raise RuntimeError("Segmented vision SDPA is an inference-only adapter")
    rope = self.rope_2d.get_freqs_cis(grid_hws=grid_hws)
    boundaries = [0]
    for height, width in grid_hws.detach().cpu().tolist():
        boundaries.append(boundaries[-1] + height * width)
    for block in self.blocks:
        hidden_states = block(hidden_states, boundaries, rope_freqs_cis=rope)
    return self.final_layernorm(hidden_states)


def enable_segmented_sdpa(vision_model):
    """Opt-in inference adapter; leave the pinned upstream source untouched."""
    for block in vision_model.encoder.blocks:
        if block.attn_implementation != "sdpa":
            raise ValueError("Segmented vision SDPA requires the sdpa vision backend")
    for block in vision_model.encoder.blocks:
        block.attention_qkvpacked = MethodType(_segmented_attention, block)
    vision_model.encoder.forward = MethodType(_segmented_encoder, vision_model.encoder)


def enable_position_cache(vision_model, *, max_bytes=64 * 1024 * 1024):
    """Cache frozen grid-dependent positions, bounded per model (not per frame)."""
    from collections import OrderedDict

    module = vision_model.patch_embed.pos_emb
    if getattr(module, "_position_cache_enabled", False):
        return
    original = module.forward
    cache = OrderedDict()
    signature = None
    total_bytes = 0

    def cached(x, grids):
        nonlocal signature, total_bytes
        if module.training or module.weight.requires_grad:
            raise RuntimeError("Position caching requires frozen inference weights")
        current = (
            module.weight.data_ptr(),
            module.weight._version,
            module.weight.dtype,
            module.weight.device,
        )
        if current != signature:
            cache.clear()
            total_bytes = 0
            signature = current
        positions = []
        for shape in grids.detach().cpu().tolist():
            key = tuple(shape)
            position = cache.get(key)
            if position is None:
                # Use the pinned upstream interpolation, including its precision.
                zero = module.weight.new_zeros(
                    (shape[0] * shape[1], module.weight.shape[-1])
                )
                grid = grids.new_tensor([shape])
                position = original(zero, grid).detach()
                size = position.numel() * position.element_size()
                if size <= max_bytes:
                    while cache and total_bytes + size > max_bytes:
                        _, old = cache.popitem(last=False)
                        total_bytes -= old.numel() * old.element_size()
                    cache[key] = position
                    total_bytes += size
            else:
                cache.move_to_end(key)
            positions.append(position)
        return x + torch.cat(positions)

    module.forward = cached
    module._position_cache_enabled = True
