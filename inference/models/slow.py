"""Semantic Grounder service; does not decide takeover."""


def create_slow(args):
    from inference.models.slow_backend.worker import (
        SlowPlusWorker,
        ThreadSlowPlusWorker,
    )
    from inference.models.slow_backend.text_policy import OrdinaryTextFirstWorker

    worker_type = ThreadSlowPlusWorker if args.single_gpu else SlowPlusWorker
    transport = (
        {"immutable_requests": True} if getattr(args, "io_optimized", False) else {}
    )
    # Explicit release opt-in; installation must occur inside the spawned worker.
    if getattr(args, "release_manifest", None):
        import json
        from pathlib import Path

        release = json.loads(Path(args.release_manifest).read_text())
        if release.get("memory_visual_cache", False):
            rank = (
                Path(args.worker_manifest).stem
                if getattr(args, "worker_manifest", None)
                else "worker"
            )
            transport["memory_feature_cache_output"] = str(
                Path(args.output) / "cache_diagnostics" / rank
            )
            transport["memory_feature_cache_verify"] = release.get(
                "memory_visual_cache_verify", False
            )
    if getattr(args, "pipeline_optimized", False) and not args.single_gpu:
        transport["shared_transport"] = True
        transport["recycle_shared"] = getattr(args, "system_optimized", False)
    if args.variant == "catchanything":
        transport["model_acceleration"] = args.preset != "eager"
        transport.update(
            input_cache=getattr(args, "experimental_input_cache", False),
            relaxed_sync=getattr(args, "experimental_relaxed_sync", False),
            cpu_threads=getattr(args, "slow_cpu_threads", 0),
            cpu_affinity=getattr(args, "slow_cpu_affinity", None),
        )
    worker = worker_type(
        config_path=args.slow_checkpoint / "inference_config.json",
        checkpoint_path=args.slow_checkpoint,
        device="cuda:0" if args.single_gpu else "cuda:1",
        precision="bfloat16",
        max_new_tokens=64,
        use_continuous_fallback=False,
        decoding_mode="mtp_continuous_iou03",
        vision_attention_backend="sdpa",
        qwen_backend="tensorrt" if args.preset == "full" else "native",
        qwen_engine=args.qwen_engine if args.preset == "full" else None,
        ar_decode_graph=False,
        **transport,
    )
    return OrdinaryTextFirstWorker(worker)
