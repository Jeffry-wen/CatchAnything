"""Build and measure the exported real-mask Qwen prefill, including KV outputs."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics

import torch
from safetensors.torch import load_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument(
        "--engine-output",
        type=Path,
        help="Separate engine profiles can reuse the same ONNX weights",
    )
    p.add_argument("--load-engine", action="store_true")
    p.add_argument("--min-sequence", type=int, default=256)
    p.add_argument("--max-sequence", type=int, default=2048)
    a = p.parse_args()
    import tensorrt as trt

    torch.cuda.set_device(0)
    logger = trt.Logger(trt.Logger.WARNING)
    engine_path = a.engine_output or a.onnx.with_suffix(".engine")
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    if not a.load_engine:
        builder = trt.Builder(logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        )
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(a.onnx.resolve())):
            raise RuntimeError(
                "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            )
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 * 1024**3)
        if any(network.get_input(i).shape[1] == -1 for i in range(network.num_inputs)):
            opt = load_file(str(a.onnx.with_suffix(".safetensors")))[
                "embeddings"
            ].shape[1]
            if not a.min_sequence <= opt <= a.max_sequence:
                p.error("The exported reference length must lie inside the profile")
            profile = builder.create_optimization_profile()
            for i in range(network.num_inputs):
                tensor = network.get_input(i)
                shapes = [
                    tuple(n if n != -1 else size for n in tensor.shape)
                    for size in (a.min_sequence, opt, a.max_sequence)
                ]
                profile.set_shape(tensor.name, *shapes)
            config.add_optimization_profile(profile)
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError("Qwen engine build failed")
        engine_path.write_bytes(bytes(serialized))
        contract_path = a.onnx.with_suffix(".contract.json")
        if contract_path.exists():
            engine_path.with_suffix(".contract.json").write_bytes(
                contract_path.read_bytes()
            )
        del serialized, network, builder, parser, config
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        raise RuntimeError("Cannot load engine")
    context = engine.create_execution_context()
    sample = load_file(str(a.onnx.with_suffix(".safetensors")), device="cuda:0")
    dtype_map = {
        trt.bfloat16: torch.bfloat16,
        trt.float16: torch.float16,
        trt.float32: torch.float32,
        trt.int64: torch.int64,
        trt.int32: torch.int32,
    }
    inputs, outputs = {}, {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            if not context.set_input_shape(name, tuple(sample[name].shape)):
                raise RuntimeError(f"Cannot set input shape: {name}")
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        dtype = dtype_map[engine.get_tensor_dtype(name)]
        shape = tuple(context.get_tensor_shape(name))
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            value = sample[name].to(dtype=dtype).contiguous()
            if tuple(value.shape) != shape:
                raise RuntimeError(f"Input shape mismatch: {name}")
            inputs[name] = value
        else:
            value = torch.empty(shape, dtype=dtype, device="cuda:0")
            outputs[name] = value
        context.set_tensor_address(name, value.data_ptr())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def enqueue():
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("Qwen TensorRT execution failed")

    for _ in range(10):
        enqueue()
    stream.synchronize()
    samples = []
    for _ in range(a.repeats):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record(stream)
        enqueue()
        end.record(stream)
        end.synchronize()
        samples.append(start.elapsed_time(end))
    hidden_error = (outputs["hidden"].float() - sample["hidden"].float()).abs()
    kv_error = max(
        (v.float() - sample[n].float()).abs().max().item()
        for n, v in outputs.items()
        if n != "hidden"
    )
    report = {
        "scope": "real MTP prefill, includes all KV outputs; excludes loading/build/warmup/frontend/binding",
        "shape": list(sample["embeddings"].shape),
        "numerical_reference": "merged PyTorch",
        "gpu": torch.cuda.get_device_name(),
        "tensorrt": trt.__version__,
        "engine_sha256": hashlib.sha256(engine_path.read_bytes()).hexdigest(),
        "median_gpu_ms": statistics.median(samples),
        "samples_ms": samples,
        "hidden_max_abs_error": hidden_error.max().item(),
        "hidden_mean_abs_error": hidden_error.mean().item(),
        "hidden_cosine": torch.nn.functional.cosine_similarity(
            outputs["hidden"].float().flatten(),
            sample["hidden"].float().flatten(),
            dim=0,
        ).item(),
        "kv_max_abs_error": kv_error,
        "finite": all(bool(torch.isfinite(v).all()) for v in outputs.values()),
        "num_layers": engine.num_layers,
    }
    inspector = engine.create_engine_inspector()
    inspector.execution_context = context
    engine_path.with_suffix(".layers.json").write_text(
        inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    )
    engine_path.with_suffix(".trt.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
