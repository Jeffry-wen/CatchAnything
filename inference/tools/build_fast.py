"""Export real fixed-shape LoRAT to ONNX/TRT and compare with native Graph.

Keeps FP32 normalization/residuals and FP16 Linear/Conv of the existing graph
model. Exports score/box maps and search features so ROI memory remains possible.
No hand-written network kernels or model architecture changes.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from inference.core.slow_fast_sys.io_utils import _image_paths, _read_rgb
from inference.models.fast import create_fast
from inference.tools.reference import load_reference
from inference.common import ROOT, sequence_key
from inference.common import sha256


class ExportLoRAT(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, template, search, mask):
        features = self.model._fusion(
            self.model._z_feat(template, mask), self.model._x_feat(search)
        )
        result = self.model.head(features)
        return result["score_map"], result["boxes"], features


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-run", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--reuse-engine", action="store_true")
    p.add_argument(
        "--max-aux-streams",
        type=int,
        default=1,
        help="Maximum auxiliary streams; 0 builds a single-stream engine",
    )
    a = p.parse_args()
    if a.max_aux_streams < 0:
        p.error("Auxiliary stream count must be nonnegative")
    if min(a.iterations, a.repeats) < 1:
        p.error("Counts must be positive")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    kwargs, identity, entry, paths, boxes = load_reference(a.reference_run)
    checkpoint = kwargs.fast_checkpoint
    fast = create_fast(kwargs)
    try:
        fast.initialize(_read_rgb(paths[0]), boxes[0].tolist())
        fast.track(_read_rgb(paths[1]), 1)
        native = fast.tracker.cuda_graph
        model = ExportLoRAT(native.model).eval()
        inputs = native.inputs
        onnx_path = a.output_dir / "lorat.onnx"
        engine_path = a.output_dir / "lorat.engine"
        import tensorrt as trt

        checkpoint_hash = sha256(checkpoint)
        if a.reuse_engine:
            from inference.models.fast_backend.lorat_tensorrt import (
                validate_engine_metadata,
            )

            previous = json.loads((a.output_dir / "report.json").read_text())
            validate_engine_metadata(
                previous,
                checkpoint_hash,
                engine_path.read_bytes(),
                trt.__version__,
                torch.cuda.get_device_name(),
            )
        logger = trt.Logger(trt.Logger.WARNING)
        build_seconds = None
        if not a.reuse_engine:
            with (
                torch.inference_mode(),
                torch.autocast("cuda", dtype=torch.float16, cache_enabled=False),
            ):
                torch.onnx.export(
                    model,
                    inputs,
                    str(onnx_path),
                    opset_version=17,
                    dynamo=False,
                    input_names=["template", "search", "mask"],
                    output_names=["score_map", "boxes", "features"],
                )
            print("ONNX exported", flush=True)
            builder = trt.Builder(logger)
            network = builder.create_network(
                1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
            )
            parser = trt.OnnxParser(network, logger)
            if not parser.parse_from_file(str(onnx_path.resolve())):
                raise RuntimeError(
                    "\n".join(
                        str(parser.get_error(i)) for i in range(parser.num_errors)
                    )
                )
            settings = builder.create_builder_config()
            settings.max_aux_streams = a.max_aux_streams
            settings.clear_flag(trt.BuilderFlag.TF32)
            settings.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 * 1024**3)
            settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
            started = time.perf_counter()
            serialized = builder.build_serialized_network(network, settings)
            build_seconds = time.perf_counter() - started
            if serialized is None:
                raise RuntimeError("TensorRT engine build failed")
            engine_path.write_bytes(bytes(serialized))
            print("Engine built", build_seconds, flush=True)
        from inference.models.fast_backend.lorat_tensorrt import LoRATTensorRTEngine

        backend = LoRATTensorRTEngine(engine_path.read_bytes(), native.bundle.device)
        engine, outputs = backend.engine, backend.outputs

        def execute():
            output = backend.execute(inputs)
            result = native.bundle.post_process(
                {"score_map": output["score_map"], "boxes": output["boxes"]}
            )
            if "packed" in native.output:
                result["packed"] = torch.cat(
                    (
                        result["box"].detach().to(torch.float64).reshape(-1),
                        result["confidence"].detach().to(torch.float64).reshape(-1),
                    )
                )
            return result

        for _ in range(3):
            execute()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = execute()
        graph.replay()
        torch.cuda.synchronize()
        expected = {k: v.clone() for k, v in native.output.items()}
        errors = {}
        for k, v in expected.items():
            delta = (result[k].float() - v.float()).abs()
            if not torch.isfinite(result[k]).all():
                raise RuntimeError("Non-finite " + k)
            errors[k] = {
                "max_abs": delta.max().item(),
                "mean_abs": delta.mean().item(),
                "reference": v.cpu().tolist(),
                "actual": result[k].cpu().tolist(),
            }
        with (
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.float16, cache_enabled=False),
        ):
            reference_features = model(*inputs)[2]
        if not torch.isfinite(outputs["features"]).all():
            raise RuntimeError("Non-finite features")
        delta = (outputs["features"] - reference_features).abs()
        errors["features"] = {
            "max_abs": delta.max().item(),
            "mean_abs": delta.mean().item(),
            "cosine": torch.nn.functional.cosine_similarity(
                outputs["features"].float().flatten(),
                reference_features.float().flatten(),
                dim=0,
            ).item(),
        }
        trials = []
        for repeat in range(a.repeats):
            order = (
                ("pytorch_graph", "tensorrt_graph")
                if repeat % 2 == 0
                else ("tensorrt_graph", "pytorch_graph")
            )
            for name in order:
                target = native.graph if name == "pytorch_graph" else graph
                for _ in range(20):
                    target.replay()
                torch.cuda.synchronize()
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                start.record()
                for _ in range(a.iterations):
                    target.replay()
                end.record()
                end.synchronize()
                trials.append(
                    {
                        "mode": name,
                        "repeat": repeat,
                        "gpu_ms": start.elapsed_time(end) / a.iterations,
                    }
                )
        report = {
            "asset_sha256": {
                f: h
                for f, h in identity["verified_assets"].items()
                if "dinov2_vit" in f or f == str(kwargs.lorat_weight)
            },
            "scope": "Fixed real input network + identical GPU box/score postprocess; both Graph replay; excludes upload/preprocess/ROI download. Includes ROI source feature output. Quality beyond this one frame unverified.",
            "gpu": torch.cuda.get_device_name(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "torch": torch.__version__,
            "tensorrt": trt.__version__,
            "precision": "Explicit ONNX mixed FP32/FP16 matching graph model; strongly typed TRT, TF32 disabled",
            "inputs": {
                name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
                for name, tensor in zip(("template", "search", "mask"), inputs)
            },
            "build_seconds": build_seconds,
            "engine_aux_streams": engine.num_aux_streams,
            "errors": errors,
            "trials": trials,
            "median_gpu_ms": {
                name: statistics.median(
                    t["gpu_ms"] for t in trials if t["mode"] == name
                )
                for name in ("pytorch_graph", "tensorrt_graph")
            },
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_sha256": checkpoint_hash,
            "engine_sha256": hashlib.sha256(engine_path.read_bytes()).hexdigest(),
        }
        (a.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        (a.output_dir / "layers.json").write_text(
            engine.create_engine_inspector().get_engine_information(
                trt.LayerInformationFormat.JSON
            )
        )
        print(
            json.dumps({k: v for k, v in report.items() if k != "trials"}, indent=2),
            flush=True,
        )
    finally:
        fast.close()


if __name__ == "__main__":
    main()
