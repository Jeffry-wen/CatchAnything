"""Local Tracker backend, independent of the cooperation policy."""


def create_fast(args):
    from inference.models.fast_backend.runtime import LocalTrackerRuntime

    from inference.compile_policy import fast_compile_enabled

    runtime = LocalTrackerRuntime(
        args.fast_checkpoint,
        engine=args.fast_engine if args.preset == "full" else None,
        compile_model=fast_compile_enabled(args),
    )
    runtime.immutable_memory_images = getattr(args, "io_optimized", False)
    runtime.lazy_memory_images = getattr(args, "pipeline_optimized", False)
    runtime.pack_results = getattr(args, "pipeline_optimized", False)
    runtime.system_optimized = getattr(args, "system_optimized", False)
    runtime.eager = args.preset == "eager"
    runtime.fast_main_cpu = getattr(args, "fast_main_cpu", None)
    runtime.cache_roi_geometry = True
    runtime.load()
    return runtime
