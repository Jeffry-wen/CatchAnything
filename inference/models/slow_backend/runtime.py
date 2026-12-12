"""Optional prefill backends without changing slow decoding policy."""

from contextlib import nullcontext
import torch
from PIL import Image
from inference.core.slow_fast_sys.slow_model import TrackingAnythingRuntime
from inference.core.inference_precision import (
    merge_llm_lora_for_inference,
    precast_linear_weights,
)
from inference.core.vision_attention import (
    enable_segmented_sdpa,
    enable_position_cache,
)


class SlowPlusRuntime(TrackingAnythingRuntime):
    def __init__(
        self,
        *,
        qwen_backend="native",
        qwen_engine=None,
        ar_decode_graph=False,
        model_acceleration=True,
        input_cache=False,
        relaxed_sync=False,
        **kwargs,
    ):
        if not model_acceleration and (qwen_backend != "native" or ar_decode_graph):
            raise ValueError(
                "Unaccelerated slow inference requires native eager execution"
            )
        super().__init__(**kwargs)
        self.relaxed_sync = relaxed_sync
        self.input_cache = None
        if input_cache:
            from inference.slow_input_cache import MemoryUploadCache

            self.input_cache = MemoryUploadCache()
            self.processor.memory_processor.expose_upload_sources = True
        self.model_acceleration = model_acceleration
        self.model.eval().requires_grad_(False)
        self.merged_layers = 0
        if model_acceleration:
            self.merged_layers = merge_llm_lora_for_inference(self.model)
            precast_linear_weights(self.model.language_model, torch.bfloat16)
            enable_segmented_sdpa(self.model.vision_model)
            enable_position_cache(self.model.vision_model)
        self.processor.memory_processor.inference_cache = True
        self.prefill = None
        self.decode_graphs = None
        if qwen_backend != "native":
            from inference.models.slow_backend.qwen_prefill import QwenPrefillAdapter

            compute = None
            if qwen_backend == "tensorrt":
                if not qwen_engine:
                    raise ValueError("TensorRT prefill requires an engine")
                from inference.models.slow_backend.qwen_prefill_tensorrt import (
                    TensorRTQwenPrefill,
                )

                compute = TensorRTQwenPrefill(
                    qwen_engine, kwargs["checkpoint_path"], self.device
                )
            elif qwen_backend != "compile":
                raise ValueError(qwen_backend)
            self.prefill = QwenPrefillAdapter(
                self.model._decoder(), compute, qwen_backend
            )
        if ar_decode_graph:
            if kwargs.get("decoding_mode") != "ar":
                raise ValueError("AR decode graph requires explicit AR mode")
            from inference.models.slow_backend.qwen_decode_graph import QwenDecodeGraphs

            self.decode_graphs = QwenDecodeGraphs(self.model._decoder())

    def _feature(self, *, current_image, **kwargs):
        # Cap only the encoder image. infer() retains the original image size
        # for normalized-box decoding; memory boxes/crops stay in original pixels.
        cap = getattr(self, "encoder_image_cap", None)
        if cap is None and not self.model_acceleration:
            cap = (1920, 1080)
        if cap is not None:
            width, height = current_image.size
            scale = min(1.0, cap[0] / width, cap[1] / height)
            if scale < 1.0:
                current_image = current_image.resize(
                    (max(1, int(width * scale)), max(1, int(height * scale))),
                    Image.Resampling.BICUBIC,
                )
        return super()._feature(current_image=current_image, **kwargs)

    def _move_input_batch(self, batch):
        if self.input_cache is None:
            return super()._move_input_batch(batch)
        return self.input_cache.move(
            batch, self.device, self.processor.memory_processor.upload_sources
        )

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()

    def _decode_box(self, *args, **kwargs):
        with self.decode_graphs.enabled() if self.decode_graphs else nullcontext():
            return super()._decode_box(*args, **kwargs)

    def diagnostics(self):
        return dict(
            encoder_image_max_size=getattr(self, "encoder_image_cap", None)
            or ([1920, 1080] if not self.model_acceleration else None),
            input_cache=(
                dict(self.input_cache.stats) if self.input_cache is not None else None
            ),
            relaxed_sync=self.relaxed_sync,
            cpu_scheduling=getattr(self, "cpu_scheduling", None),
            model_acceleration=self.model_acceleration,
            merged_layers=self.merged_layers,
            vision_position_cache=bool(
                getattr(
                    self.model.vision_model.patch_embed.pos_emb,
                    "_position_cache_enabled",
                    False,
                )
            ),
            prefill=(
                self.prefill.diagnostics() if self.prefill else {"backend": "native"}
            ),
            decode=self.decode_graphs.diagnostics() if self.decode_graphs else None,
        )
