"""Optional TensorRT prefill with live masks, positions and all layer KV outputs.

One engine/context is loaded once per slow runtime. Cached decoding remains in
PyTorch. A profile miss returns None for a counted native fallback. Outputs are
allocated per request so an engine call cannot overwrite a retained KV cache.
"""

from inference.asset_paths import resolve_asset
import hashlib
import json
from pathlib import Path

import torch
from inference.common import sha256


class TensorRTQwenPrefill:
    def __init__(self, path, checkpoint, device):
        import tensorrt as trt

        path, checkpoint = Path(path).resolve(), Path(checkpoint).resolve()
        contract = json.loads(path.with_suffix(".contract.json").read_text())
        for asset, digest in contract.get("asset_sha256", {}).items():
            if sha256(resolve_asset(asset)) != digest:
                raise ValueError("Qwen engine checkpoint asset differs: " + asset)
        identity = checkpoint / "release.json" if checkpoint.is_dir() else checkpoint
        if (
            contract["checkpoint_identity_sha256"]
            != hashlib.sha256(identity.read_bytes()).hexdigest()
        ):
            raise ValueError(
                "Qwen engine checkpoint identity differs from the loaded model"
            )
        if contract.get("merge_order") != "checkpoint_fp32_lora_then_bf16_precast":
            raise ValueError(
                "Re-export Qwen: engine must merge checkpoint FP32 LoRA before casting"
            )
        if not contract["merged_lora_layers"]:
            raise ValueError("Qwen engine must contain the merged LoRA weights")
        report = json.loads(path.with_suffix(".trt.json").read_text())
        if report["tensorrt"] != trt.__version__ or report[
            "gpu"
        ] != torch.cuda.get_device_name(device):
            raise ValueError(
                "Qwen engine TensorRT/GPU differs from its build environment"
            )
        if not report["finite"]:
            raise ValueError("Qwen engine validation contains nonfinite outputs")
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.trt = trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != report["engine_sha256"]:
            raise ValueError("Qwen engine differs from its numerical validation report")
        self.engine = self.runtime.deserialize_cuda_engine(data)
        if self.engine is None:
            raise RuntimeError("Cannot deserialize Qwen engine")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Cannot create Qwen engine context")
        self.num_layers = contract["num_layers"]
        self.calls = 0
        self.profile_misses = 0
        self.missed_lengths = set()
        self.dtypes = {
            trt.bfloat16: torch.bfloat16,
            trt.float16: torch.float16,
            trt.float32: torch.float32,
            trt.int64: torch.int64,
            trt.int32: torch.int32,
        }

    def __call__(self, embeddings, positions, mask):
        engine, context = self.engine, self.context
        sources = {"embeddings": embeddings, "positions": positions, "mask": mask}
        if mask is None:
            self.profile_misses += 1
            return None
        for name, value in sources.items():
            if value.device != self.device:
                raise ValueError("Qwen input and engine must use the same device")
            shape = tuple(engine.get_tensor_shape(name))
            if -1 in shape:
                minimum, _, maximum = engine.get_tensor_profile_shape(name, 0)
                supported = len(value.shape) == len(minimum) and all(
                    lo <= n <= hi for n, lo, hi in zip(value.shape, minimum, maximum)
                )
            else:
                supported = tuple(value.shape) == shape
            if not supported:
                self.missed_lengths.add(int(embeddings.shape[1]))
                self.profile_misses += 1
                return None
        # Execute in the caller's current stream, including the slow-worker
        # stream in a concurrent run. No intermediate CPU synchronization.
        buffers = {}
        for name, value in sources.items():
            value = value.to(
                dtype=self.dtypes[engine.get_tensor_dtype(name)]
            ).contiguous()
            buffers[name] = value
            if not context.set_input_shape(name, tuple(value.shape)):
                raise RuntimeError(f"Cannot set Qwen input shape: {name}")
            context.set_tensor_address(name, value.data_ptr())
        names = ["hidden"] + [
            f"{kind}_{i}" for i in range(self.num_layers) for kind in ("key", "value")
        ]
        for name in names:
            value = torch.empty(
                tuple(context.get_tensor_shape(name)),
                device=self.device,
                dtype=self.dtypes[engine.get_tensor_dtype(name)],
            )
            buffers[name] = value
            context.set_tensor_address(name, value.data_ptr())
        stream = torch.cuda.current_stream(self.device)
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("Qwen TensorRT execution failed")
        for value in buffers.values():
            value.record_stream(stream)
        self.calls += 1
        return tuple(buffers[name] for name in names)
