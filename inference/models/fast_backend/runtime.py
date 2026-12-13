"""Local Tracker with separate main and candidate graphs."""

from inference.models.fast_backend.graph_runtime import FastPlusRuntime


class LocalTrackerRuntime(FastPlusRuntime):
    def __init__(self, checkpoint, *, engine=None, compile_model=False):
        if engine and compile_model:
            raise ValueError("TRT and compile are mutually exclusive")
        super().__init__(checkpoint, engine=engine, compile_model=compile_model)
        self.stable_memory_cache = True

    def diagnostics(self):
        return dict(
            super().diagnostics(),
            variant="CatchAnything",
            checkpoint=str(self.checkpoint),
            architecture="LoRAT-L-378",
            backend=(
                "native_eager"
                if getattr(self, "eager", False)
                else (
                    "tensorrt"
                    if self.engine
                    else "compiled_graph"
                    if self.compile_model
                    else "native_graph"
                )
            ),
            bridge=False,
            cache_roi_geometry=self.cache_roi_geometry,
        )
