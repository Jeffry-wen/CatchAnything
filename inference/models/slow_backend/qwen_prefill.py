"""Tensor-only Qwen prefill boundary for compiler/engine comparisons.

Accepts the already prepared embedding, original RoPE positions and complete
additive mask. Returns hidden states plus all per-layer K/Vs, so MTP can crop
speculative positions and continue cached fallback. No visual or sampling logic.
"""

import torch
from transformers.cache_utils import DynamicCache
from contextlib import nullcontext


class QwenPrefill(torch.nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.layers = decoder.layers
        self.norm = decoder.norm

    def forward(self, embeddings, positions, mask):
        cache = DynamicCache()
        hidden = embeddings
        for layer in self.layers:
            hidden = layer(
                hidden,
                attention_mask=mask,
                position_ids=positions,
                past_key_value=cache,
                use_cache=True,
                output_attentions=False,
            )[0]
        return (
            self.norm(hidden),
            *(value for pair in cache.to_legacy_cache() for value in pair),
        )


class QwenPrefillAdapter:
    """Replace initial forwards; preserve the native cached decode path.

    The mask is generated outside the graph through the live tracking/MTP
    context. Compile once on the first warmup request. Later guard misses use
    native inference and are counted; no new compilation interrupts a video.
    """

    def __init__(self, decoder, compute=None, backend="compile"):
        self.backend = backend
        self.decoder = decoder
        self.original_forward = decoder.forward
        self.compute = (
            compute
            if compute is not None
            else torch.compile(
                QwenPrefill(decoder).eval(),
                fullgraph=True,
                dynamic=True,
                mode="max-autotune-no-cudagraphs",
            )
        )
        self.calls = 0
        self.native_calls = 0
        self.guard_fallbacks = 0
        decoder.forward = self.forward

    def forward(self, *args, **kwargs):
        from transformers.modeling_outputs import BaseModelOutputWithPast

        config = self.decoder.config
        embeddings = kwargs.get("inputs_embeds")

        def option(name):
            value = kwargs.get(name)
            return getattr(config, name) if value is None else value

        eligible = (
            not args
            and not self.decoder.training
            and embeddings is not None
            and kwargs.get("input_ids") is None
            and kwargs.get("past_key_values") is None
            and option("use_cache")
            and (
                config.use_return_dict
                if kwargs.get("return_dict") is None
                else kwargs["return_dict"]
            )
            and not option("output_attentions")
            and not option("output_hidden_states")
            and kwargs.get("sub_sample_lengths") is None
        )
        if not eligible:
            self.native_calls += 1
            return self.original_forward(*args, **kwargs)
        length = embeddings.shape[1]
        positions = kwargs.get("position_ids")
        if positions is None:
            positions = kwargs.get("cache_position")
            if positions is None:
                positions = torch.arange(length, device=embeddings.device)
        positions = positions.view(-1, length).long()
        mask = self.decoder._create_attention_mask(
            input_ids=None,
            position_ids=positions,
            inputs_embeds=embeddings,
            sub_sample_lengths=None,
            is_packing_mode=False,
            past_key_values_length=0,
            use_cache=True,
            output_attentions=False,
            device=embeddings.device,
        )
        stance = (
            torch.compiler.set_stance("fail_on_recompile")
            if self.backend == "compile" and self.calls
            else nullcontext()
        )
        try:
            with stance:
                output = self.compute(embeddings, positions, mask)
        except RuntimeError as exc:
            if (
                str(exc)
                != "Detected recompile when torch.compile stance is 'fail_on_recompile'"
            ):
                raise
            self.guard_fallbacks += 1
            output = None
        if output is None:
            self.native_calls += 1
            return self.original_forward(*args, **kwargs)
        cache = tuple(zip(output[1::2], output[2::2]))
        self.calls += 1
        return BaseModelOutputWithPast(
            last_hidden_state=output[0], past_key_values=cache
        )

    def diagnostics(self):
        return {
            "backend": self.backend,
            "prefill_calls": self.calls,
            "native_calls": self.native_calls,
            "guard_fallbacks": self.guard_fallbacks,
            "profile_misses": getattr(self.compute, "profile_misses", 0),
            "missed_lengths": sorted(getattr(self.compute, "missed_lengths", ())),
        }
