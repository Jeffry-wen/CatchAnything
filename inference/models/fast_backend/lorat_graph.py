"""Reusable fixed-shape LoRAT graph, owned by one sequential tracker.

Inputs are copied into stable buffers on every replay, including after template
reset. Output buffers are overwritten on the next call: consume them immediately.
Linear/Conv weights are converted once to the autocast dtype on a private model.
Normalization and residual parameters retain their original precision. GPU
postprocessing is included in the captured graph.
"""

import copy
import time

import torch


class LoRATGraph:
    def __init__(
        self,
        bundle,
        inputs,
        *,
        precast_weights=True,
        compile_model=False,
        tensorrt_engine=None,
        checkpoint=None,
        pack_results=False,
    ):
        setup_start = time.perf_counter()
        self.bundle = bundle
        self.pack_results = pack_results
        if tensorrt_engine:
            if compile_model:
                raise ValueError(
                    "Use either TensorRT or torch.compile for the fast model"
                )
            from inference.models.fast_backend.lorat_tensorrt import LoRATTensorRTModel

            self.model = LoRATTensorRTModel(tensorrt_engine, checkpoint, bundle.device)
        else:
            self.model = (
                prepare_graph_model(bundle) if precast_weights else bundle.model
            )
        if compile_model:
            self.model = torch.compile(
                self.model,
                fullgraph=True,
                dynamic=False,
                mode="max-autotune-no-cudagraphs",
            )
        self.inputs = tuple(t.clone() for t in inputs)
        self.signature = tuple((t.shape, t.dtype, t.device) for t in inputs)
        self._static_token = None
        self.copy_statistics = dict(search=0, template=0, mask=0, static_skips=0)
        self.graph = torch.cuda.CUDAGraph()
        self.roi_inputs = None

        def retain_head(module, args, output):
            self.roi_inputs = (args[0].detach(), output)

        handle = self.model.head.register_forward_hook(retain_head)
        stream = torch.cuda.Stream(device=bundle.device)
        current = torch.cuda.current_stream(bundle.device)
        stream.wait_stream(current)
        try:
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._forward()
            current.wait_stream(stream)
            current.synchronize()
            with torch.cuda.device(bundle.device), torch.cuda.graph(self.graph):
                self.output = self._forward()
        finally:
            handle.remove()
        self.setup_seconds = time.perf_counter() - setup_start

    def _forward(self):
        with (
            torch.inference_mode(),
            torch.autocast(
                "cuda",
                dtype=self.bundle.amp_dtype,
                enabled=self.bundle.use_amp,
                cache_enabled=False,
            ),
        ):
            result = self.bundle.post_process(self.model(*self.inputs))
            if self.pack_results:
                result["packed"] = torch.cat(
                    (
                        result["box"].detach().to(torch.float64).reshape(-1),
                        result["confidence"]
                        .detach()
                        .float()
                        .to(torch.float64)
                        .reshape(-1),
                    )
                )
            return result

    def __call__(self, inputs, *, static_token=None):
        if tuple((t.shape, t.dtype, t.device) for t in inputs) != self.signature:
            raise ValueError("LoRAT CUDA Graph input geometry, dtype or device changed")
        with torch.inference_mode():
            update_static = (
                static_token is None or static_token is not self._static_token
            )
            for index, (target, source) in enumerate(zip(self.inputs, inputs)):
                if index != 1 and not update_static:
                    self.copy_statistics["static_skips"] += 1
                    continue
                target.copy_(source)
                self.copy_statistics[("template", "search", "mask")[index]] += 1
            self._static_token = static_token
            self.graph.replay()
        return self.output


def prepare_graph_model(bundle):
    """Avoid repeating AMP weight casts without changing the shared eager model."""
    if not bundle.use_amp:
        return bundle.model
    model = copy.deepcopy(bundle.model)
    # Runtime ROI hooks belong to the eager tracker; this graph owns its hook.
    model.head._forward_hooks.clear()
    model.head._forward_hooks_with_kwargs.clear()
    model.head._forward_hooks_always_called.clear()
    for module in model.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d)):
            module.to(dtype=bundle.amp_dtype)
    return model
