"""Bounded, model-local CUDA Graph for pinned Qwen single-token AR decoding.

Prefill remains eager. Graphs own fixed-capacity KV buffers; real positions and
all key validity (including empty memory slots) are copied on each replay. The
unused tail stays masked. Only one sequential generation may own this adapter.
Returned hidden states and cache views are consumed before the next forward.
"""

from collections import OrderedDict
from contextlib import contextmanager
import time

import torch
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast


class _PaddedDecodeCache(Cache):
    """Internal cache width adapter for the pinned Qwen attention implementation.

    Qwen derives its attention width as get_seq_length() + one new token.
    Exposing capacity-1 keeps that width fixed. Actual write/rotary positions
    are separate GPU inputs, and only real-length views escape to generation.
    """

    def __init__(self, past, capacity, index):
        super().__init__(layers=[])
        self.capacity = capacity
        self.index = index
        self.buffers = tuple(
            tuple(t.new_zeros((*t.shape[:2], capacity, t.shape[-1])) for t in pair)
            for pair in past
        )

    def get_seq_length(self, layer_idx=0):
        return self.capacity - 1

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        key, value = self.buffers[layer_idx]
        key.index_copy_(2, self.index, key_states)
        value.index_copy_(2, self.index, value_states)
        return key, value

    def adopt(self, past, length):
        for target_pair, source_pair in zip(self.buffers, past):
            for target, source in zip(target_pair, source_pair):
                view = target[:, :, :length, :]
                if (
                    view.data_ptr() != source.data_ptr()
                    or view.stride() != source.stride()
                ):
                    view.copy_(source)

    def real_cache(self, length):
        return tuple(tuple(t[:, :, :length, :] for t in pair) for pair in self.buffers)


class _DecodeGraph:
    def __init__(self, owner, past, kwargs, capacity, length):
        self.owner = owner
        self.capacity = capacity
        source = kwargs.get("inputs_embeds")
        self.input_mode = "inputs_embeds" if source is not None else "input_ids"
        source = kwargs[self.input_mode]
        self.input = torch.empty_like(source)
        self.index = torch.zeros(1, dtype=torch.long, device=source.device)
        self.positions = self.index.new_empty((1, 1))
        self.cache = _PaddedDecodeCache(past, capacity, self.index)
        # Qwen builds this mask after embedding lookup, in embedding precision.
        dtype = (
            source.dtype
            if self.input_mode == "inputs_embeds"
            else owner.decoder.embed_tokens.weight.dtype
        )
        self.mask = torch.empty((1, 1, 1, capacity), dtype=dtype, device=source.device)
        self.mask_shape = torch.empty(
            (1, 1, owner.decoder.config.hidden_size), dtype=dtype, device=source.device
        )
        with torch.inference_mode(False):
            self.graph = torch.cuda.CUDAGraph()
        self.mask_function = lambda **kwargs: self.mask
        self.compute = self._compute
        if owner.compile_model:
            self.compute = torch.compile(
                self.compute, fullgraph=True, mode="max-autotune-no-cudagraphs"
            )
        self.prepare(past, kwargs, length)
        current = torch.cuda.current_stream(source.device)
        stream = torch.cuda.Stream(device=source.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._forward()
        current.wait_stream(stream)
        current.synchronize()
        # Retain model-owned RoPE buffers referenced by captured kernels.
        self.constants = tuple(owner.decoder.buffers())
        # Shared CUDA RNG registration must create ordinary bookkeeping tensors.
        with (
            torch.inference_mode(False),
            torch.cuda.device(source.device),
            torch.cuda.graph(self.graph, capture_error_mode="thread_local"),
        ):
            self.output = self._forward()

    def prepare(self, past, kwargs, length):
        self.cache.adopt(past, length)
        self.input.copy_(kwargs[self.input_mode])
        self.index.fill_(length)
        positions = kwargs.get("position_ids")
        if positions is None:
            self.positions.copy_(self.index[None])
        else:
            self.positions.copy_(positions)
        # Use the live tracking mask, not a closure retained from an old request.
        mask = self.owner.decoder._create_attention_mask(
            inputs_embeds=self.mask_shape,
            past_key_values_length=length,
            input_ids=None,
            position_ids=self.positions,
            sub_sample_lengths=None,
            is_packing_mode=False,
            use_cache=True,
            output_attentions=False,
            device=self.input.device,
        )
        if mask is None or mask.shape != (1, 1, 1, length + 1):
            raise ValueError("Decode Graph requires the explicit tracking key mask")
        self.mask.fill_(-torch.inf)
        self.mask[..., : length + 1].copy_(mask)

    def _compute(self):
        return self.owner.original_forward(
            **{self.input_mode: self.input},
            position_ids=self.positions,
            cache_position=self.index,
            past_key_values=self.cache,
            use_cache=True,
            return_dict=True,
            output_attentions=False,
            output_hidden_states=False,
        ).last_hidden_state

    def _forward(self):
        decoder = self.owner.decoder
        original_mask = decoder._create_attention_mask
        decoder._create_attention_mask = self.mask_function
        try:
            with (
                torch.inference_mode(),
                torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False),
            ):
                return self.compute()
        finally:
            decoder._create_attention_mask = original_mask

    def replay(self, past, kwargs, length):
        with torch.inference_mode():
            self.prepare(past, kwargs, length)
            self.graph.replay()
        cache = self.cache.real_cache(length + 1)
        if isinstance(kwargs["past_key_values"], DynamicCache):
            cache = DynamicCache.from_legacy_cache(cache)
        return BaseModelOutputWithPast(
            last_hidden_state=self.output, past_key_values=cache
        )


class QwenDecodeGraphs:
    def __init__(
        self, decoder, *, reserve=64, bucket_size=128, max_graphs=4, compile_model=False
    ):
        if decoder.training or any(p.requires_grad for p in decoder.parameters()):
            raise ValueError("Decode Graph requires frozen inference weights")
        if decoder.config.rope_scaling is not None:
            raise ValueError(
                "Decode Graph does not support sequence-dependent RoPE scaling"
            )
        if min(reserve, bucket_size, max_graphs) < 1:
            raise ValueError("Decode Graph bounds must be positive")
        self.compile_model = bool(compile_model)
        self.decoder = decoder
        self.original_forward = decoder.forward
        self.reserve = reserve
        self.bucket_size = bucket_size
        self.max_graphs = max_graphs
        self.graphs = OrderedDict()
        self.active = False
        self.captures = 0
        self.replays = 0
        self.capture_seconds = 0.0
        decoder.forward = self.forward

    @contextmanager
    def enabled(self):
        if self.active:
            raise RuntimeError("Decode Graph has one sequential owner")
        self.active = True
        try:
            yield
        finally:
            self.active = False

    def forward(self, *args, **kwargs):
        source = kwargs.get("inputs_embeds")
        if source is None:
            source = kwargs.get("input_ids")
        past = kwargs.get("past_key_values")
        attentions = kwargs.get("output_attentions")
        hidden_states = kwargs.get("output_hidden_states")
        attentions = (
            self.decoder.config.output_attentions if attentions is None else attentions
        )
        hidden_states = (
            self.decoder.config.output_hidden_states
            if hidden_states is None
            else hidden_states
        )
        eligible = (
            self.active
            and not args
            and source is not None
            and source.device.type == "cuda"
            and tuple(source.shape[:2]) == (1, 1)
            and past is not None
            and kwargs.get("use_cache")
            and kwargs.get("return_dict")
            and not attentions
            and not hidden_states
            and kwargs.get("sub_sample_lengths") is None
        )
        if not eligible:
            return self.original_forward(*args, **kwargs)
        if isinstance(past, DynamicCache):
            past = past.to_legacy_cache()
        elif not isinstance(past, tuple):
            return self.original_forward(*args, **kwargs)
        if not past or past[0][0].shape[-2] == 0:
            return self.original_forward(*args, **kwargs)
        length = past[0][0].shape[-2]
        capacity = (
            (length + self.reserve + self.bucket_size - 1) // self.bucket_size
        ) * self.bucket_size
        mode = (
            "inputs_embeds" if kwargs.get("inputs_embeds") is not None else "input_ids"
        )
        key = (capacity, mode, source.dtype, source.device)
        # A reused graph may already have enough room as the continuation grows.
        matching = [k for k in self.graphs if k[1:] == key[1:] and length < k[0]]
        if matching:
            key = min(matching, key=lambda k: k[0])
        if key not in self.graphs:
            started = time.perf_counter()
            graph = _DecodeGraph(self, past, kwargs, key[0], length)
            self.capture_seconds += time.perf_counter() - started
            self.captures += 1
            self.graphs[key] = graph
            while len(self.graphs) > self.max_graphs:
                self.graphs.popitem(last=False)
        self.graphs.move_to_end(key)
        self.replays += 1
        return self.graphs[key].replay(past, kwargs, length)

    def diagnostics(self):
        return {
            "compiled": self.compile_model,
            "captures": self.captures,
            "replays": self.replays,
            "capture_seconds": self.capture_seconds,
            "capacities": [k[0] for k in self.graphs],
            "kv_bytes": sum(
                t.numel() * t.element_size()
                for graph in self.graphs.values()
                for pair in graph.cache.buffers
                for t in pair
            ),
        }
