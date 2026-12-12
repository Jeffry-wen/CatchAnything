"""Shared LoRAT graph execution with independent main/candidate buffers.

The merged Local Tracker uses these execution methods via fast_backend/runtime.py; checkpoint loading
remains owned by the native runtime, with no bridge or adapter head."""

import copy

from inference.models.fast_backend.native import NativeAllLoRARuntime
from inference.core.slow_fast_sys.lorat_adapter import LoRATTracker
from inference.core.slow_fast_sys.memory_runtime import LocalTrackerMemoryRuntime
from inference.models.fast_backend.lorat_graph import LoRATGraph
from inference.cpu_scheduling import pin_main_thread


class PlusTracker(LoRATTracker):
    def __init__(self, owner, role="candidate"):
        super().__init__(owner.params, "tnl2k")
        self.owner = owner
        self.role = role

    def initialize(self, image, info):
        result = super().initialize(image, info)
        # Each initialization owns a new immutable template/mask pair. Tokens
        # also distinguish sequential candidates sharing the same graph.
        self._template_token = object()
        return result

    def _forward(self, bundle, search):
        if getattr(self.owner, "eager", False):
            result = super()._forward(bundle, search)
            if getattr(self.owner, "pack_results", False):
                import torch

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
            self.owner.forward_counts[self.role] += 1
            return result
        inputs = (self.template, search, self.template_mask)
        graph = self.owner.graphs.get(self.role)
        if graph is None:
            if self.owner.graphs_sealed:
                raise RuntimeError(
                    "Warm up both graph roles before concurrent inference"
                )
            graph = LoRATGraph(
                bundle,
                inputs,
                tensorrt_engine=self.owner.engine,
                compile_model=self.owner.compile_model,
                checkpoint=self.owner.checkpoint,
                pack_results=getattr(self.owner, "pack_results", False),
            )
            self.owner.graphs[self.role] = graph
        self.cuda_graph = graph
        self.owner.forward_counts[self.role] += 1
        token = (
            getattr(self, "_template_token", None)
            if getattr(self.owner, "system_optimized", False)
            else None
        )
        return graph(inputs, static_token=token)


class FastPlusRuntime(NativeAllLoRARuntime):
    def __init__(self, checkpoint, *, engine=None, compile_model=False):
        super().__init__(checkpoint, handoff_acceleration=True)
        self.engine = engine
        self.compile_model = compile_model
        self.graphs = {}
        self.forward_counts = dict(main=0, candidate=0)
        self.graphs_sealed = False
        self._candidate_prototype = None

    def create_candidate_tracker(self):
        # Sequential candidate branches share scratch buffers; the main branch
        # has a different graph, so candidate probes cannot corrupt memory ROI.
        if self._candidate_prototype is None:
            self._candidate_prototype = PlusTracker(self)
            from inference.core.slow_fast_sys.image_upload import ImageUploader

            self._candidate_prototype.image_uploader = ImageUploader(self.device)
        return copy.copy(self._candidate_prototype)

    @pin_main_thread
    def track(self, image_rgb, frame_idx):
        self.tracker.role = "main"
        self.tracker.cuda_graph_enabled = False
        result = LocalTrackerMemoryRuntime.track(self, image_rgb, frame_idx)
        if not getattr(self, "eager", False):
            self._roi_inputs = self.tracker.cuda_graph.roi_inputs
        self._roi_frame = frame_idx
        return result

    def seal_graphs(self):
        if getattr(self, "eager", False):
            if self.graphs:
                raise RuntimeError("Eager runtime must not capture CUDA graphs")
            return
        if set(self.graphs) != {"main", "candidate"}:
            raise RuntimeError("Main and candidate graphs must both be warmed up")
        self.graphs_sealed = True

    def diagnostics(self):
        return dict(
            main_thread_affinity=getattr(self, "main_thread_affinity", None),
            engine=str(self.engine) if self.engine else None,
            compiled=self.compile_model,
            compile_mode="max-autotune-no-cudagraphs" if self.compile_model else None,
            graph_setup_seconds={
                role: graph.setup_seconds for role, graph in self.graphs.items()
            },
            eager=getattr(self, "eager", False),
            graph_roles=sorted(self.graphs),
            sealed=self.graphs_sealed,
            cumulative_forward_counts=dict(self.forward_counts),
            graph_input_copies={
                role: dict(graph.copy_statistics) for role, graph in self.graphs.items()
            },
        )
