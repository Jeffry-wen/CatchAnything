"""Fixed-shape LoRAT TensorRT execution shared by inference and export validation.

Inference loads an engine with matching checkpoint/environment metadata. Build
and validation tools may execute serialized engine bytes before writing a report.
Each tracker owns one context and stable outputs, overwritten on the next call.
"""

from inference.common import sha256
from inference.asset_paths import resolve_asset
import hashlib
import json
from pathlib import Path

import torch

INPUT_NAMES = ("template", "search", "mask")
OUTPUT_NAMES = ("score_map", "boxes", "features")


def validate_engine_metadata(metadata, checkpoint_hash, data, trt_version, gpu):
    """Check provenance before loading or reusing a compiled engine."""
    if metadata["checkpoint_sha256"] != checkpoint_hash:
        raise ValueError("LoRAT engine checkpoint does not match tracker weights")
    if metadata["engine_sha256"] != hashlib.sha256(data).hexdigest():
        raise ValueError("LoRAT engine differs from export report")
    if metadata["tensorrt"] != trt_version or metadata["gpu"] != gpu:
        raise ValueError("LoRAT engine TensorRT/GPU differs from its build environment")


class LoRATTensorRTEngine:
    """One engine/context and its buffers; enqueue on the caller's CUDA stream."""

    def __init__(self, data: bytes, device):
        import tensorrt as trt

        self.device = torch.device(device)
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        with torch.cuda.device(self.device):
            self.engine = self.runtime.deserialize_cuda_engine(data)
            if self.engine is None:
                raise RuntimeError("LoRAT engine cannot be deserialized")
            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise RuntimeError("LoRAT engine context creation failed")
            dtypes = {
                trt.float32: torch.float32,
                trt.float16: torch.float16,
                trt.int64: torch.int64,
                trt.int32: torch.int32,
                trt.bool: torch.bool,
            }
            self.input_specs = {
                name: (
                    tuple(self.engine.get_tensor_shape(name)),
                    dtypes[self.engine.get_tensor_dtype(name)],
                )
                for name in INPUT_NAMES
            }
            self.outputs = {
                name: torch.empty(
                    tuple(self.engine.get_tensor_shape(name)),
                    device=self.device,
                    dtype=dtypes[self.engine.get_tensor_dtype(name)],
                )
                for name in OUTPUT_NAMES
            }

    def execute(self, inputs):
        if len(inputs) != len(INPUT_NAMES):
            raise ValueError("LoRAT engine requires template, search, mask")
        for name, tensor in zip(INPUT_NAMES, inputs):
            shape, dtype = self.input_specs[name]
            if (
                tensor.device != self.device
                or tuple(tensor.shape) != shape
                or tensor.dtype != dtype
                or not tensor.is_contiguous()
            ):
                raise ValueError(
                    "LoRAT engine input device/shape/dtype/stride mismatch: " + name
                )
            self.context.set_tensor_address(name, tensor.data_ptr())
        for name, tensor in self.outputs.items():
            self.context.set_tensor_address(name, tensor.data_ptr())
        if not self.context.execute_async_v3(
            torch.cuda.current_stream(self.device).cuda_stream
        ):
            raise RuntimeError("LoRAT TensorRT enqueue failed")
        return self.outputs


class _HeadOutputs(torch.nn.Module):
    def forward(self, features, scores, boxes):
        # Keep the existing same-frame ROI forward-hook contract.
        return {"score_map": scores, "boxes": boxes}


class LoRATTensorRTModel(torch.nn.Module):
    """Validated inference model with the same head hook as native LoRAT."""

    def __init__(self, path, checkpoint, device):
        super().__init__()
        import tensorrt as trt

        path = Path(path).resolve()
        metadata = json.loads((path.parent / "report.json").read_text())
        checkpoint_hash = sha256(checkpoint)
        for asset, digest in metadata.get("asset_sha256", {}).items():
            if sha256(resolve_asset(asset)) != digest:
                raise ValueError("LoRAT engine base asset differs: " + asset)
        data = path.read_bytes()
        validate_engine_metadata(
            metadata,
            checkpoint_hash,
            data,
            trt.__version__,
            torch.cuda.get_device_name(device),
        )
        self.backend = LoRATTensorRTEngine(data, device)
        self.head = _HeadOutputs()
        self.eval()

    def forward(self, template, search, mask):
        outputs = self.backend.execute((template, search, mask))
        return self.head(outputs["features"], outputs["score_map"], outputs["boxes"])
