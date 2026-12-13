"""One bounded spawned slow worker; CUDA state and memory snapshots never shared."""

import copy
import multiprocessing as mp
import queue
import time
import traceback
import threading


def _immutable_slots(slots, *, retain_cuda=False):
    """Detach mutable slot metadata while retaining owned read-only pixels."""
    memo = {}
    from inference.cuda_jpeg_reader import CudaRGB

    for slot in slots:
        pixels = getattr(slot, "image_rgb", None)
        if isinstance(pixels, CudaRGB):
            if not retain_cuda:
                raise ValueError(
                    "CUDA image references require the same-process thread worker"
                )
            memo[id(pixels)] = pixels
        elif pixels is not None and not pixels.flags.writeable:
            memo[id(pixels)] = pixels
    return copy.deepcopy(slots, memo)


def _stream_worker(*args):
    import torch

    device = args[-1]["device"]
    torch.cuda.set_device(device)
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        _worker(*args)


def _worker(requests, responses, ready, kwargs):
    try:
        from PIL import Image
        import torch

        torch.cuda.set_device(kwargs["device"])
        from inference.models.slow_backend.runtime import SlowPlusRuntime

        cache_output = kwargs.pop("memory_feature_cache_output", None)
        cache_verify = kwargs.pop("memory_feature_cache_verify", False)
        if cache_output is not None:
            from pathlib import Path
            from inference.models.slow_backend.memory_cache import install

            Path(cache_output).mkdir(parents=True, exist_ok=True)
            install(cache_output, verify=cache_verify)
        from inference.cpu_scheduling import configure as configure_cpu

        scheduling = configure_cpu(
            kwargs.pop("cpu_threads", 0), kwargs.pop("cpu_affinity", None)
        )
        runtime = SlowPlusRuntime(**kwargs)
        runtime.cpu_scheduling = scheduling
        runtime.processor.memory_processor.inference_cache = True
        ready.put({"ok": True})
        previous_sequence = None
        while True:
            task = requests.get()
            if task is None:
                return
            if task["sequence"] != previous_sequence or task["frame"] == 0:
                runtime.processor.memory_processor._inference_crop_cache = {}
                previous_sequence = task["sequence"]
            start = time.perf_counter()
            import numpy as np

            handles = []
            try:
                if "shared_image" in task:
                    from inference.shared_rgb import attach_task

                    handles = attach_task(task)
                prediction = runtime.localize(
                    current_image=Image.fromarray(np.asarray(task["image"])),
                    current_frame=task["frame"],
                    language=task["language"],
                    memory_slots=task["slots"],
                ).to_json()
            finally:
                # Drop views before acknowledging, so the parent can reuse data.
                task.pop("image", None)
                for slot in task["slots"]:
                    if slot is not None:
                        slot.image_rgb = None
                for handle in handles:
                    handle.close()
            condition = {"backend_diagnostics": runtime.diagnostics()}
            responses.put(
                {
                    "id": task["id"],
                    "sequence": task["sequence"],
                    "frame": task["frame"],
                    "prediction": prediction,
                    "worker_seconds": time.perf_counter() - start,
                    "finished": time.perf_counter(),
                    **condition,
                }
            )
    except BaseException:
        error = {"error": traceback.format_exc()}
        ready.put(error)
        responses.put(error)


class SlowPlusWorker:
    def __init__(self, **kwargs):
        shared_transport = kwargs.pop("shared_transport", False)
        recycle_shared = kwargs.pop("recycle_shared", False)
        self.shared_pool = None
        if shared_transport:
            from inference.shared_rgb import SharedRGBPool

            self.shared_pool = SharedRGBPool(recycle=recycle_shared)
        self.immutable_requests = kwargs.pop("immutable_requests", False)
        self.result_timeout = 900 if kwargs.get("qwen_backend") == "compile" else 180
        ctx = mp.get_context("spawn")
        self.requests, self.responses, ready = ctx.Queue(1), ctx.Queue(1), ctx.Queue(1)
        self.process = ctx.Process(
            target=_stream_worker,
            args=(self.requests, self.responses, ready, kwargs),
            daemon=True,
        )
        self.pending = None
        self.counter = 0
        self.process.start()
        try:
            status = ready.get(timeout=180)
            if "error" in status:
                raise RuntimeError(status["error"])
            ready.close()
            ready.join_thread()
        except BaseException:
            self.close()
            raise

    def submit(self, sequence, frame, image, language, slots):
        if self.pending is not None:
            raise RuntimeError("Only one slow task may be in flight")
        self.counter += 1
        # Detach all CPU data before multiprocessing's feeder thread serializes it.
        pool = getattr(self, "shared_pool", None)
        if pool is not None:
            image_descriptor, detached_slots, descriptors = pool.pack(
                image, slots, sequence
            )
            task = dict(
                id=self.counter,
                sequence=sequence,
                frame=frame,
                language=language,
                shared_image=image_descriptor,
                slots=detached_slots,
                shared_slots=descriptors,
            )
        elif getattr(self, "immutable_requests", False):
            import numpy as np

            # Never send CUDA objects into the spawned slow process. Immutable
            # CPU storage stays alive through the feeder's task reference.
            pixels = np.asarray(image)
            if pixels.flags.writeable:
                pixels = pixels.copy()
                pixels.flags.writeable = False
            task = dict(
                id=self.counter,
                sequence=sequence,
                frame=frame,
                image=pixels,
                language=language,
                slots=_immutable_slots(slots),
            )
        else:
            task = {
                "id": self.counter,
                "sequence": sequence,
                "frame": frame,
                "image": image.copy(),
                "language": language,
                "slots": copy.deepcopy(slots),
            }
        self.pending = (self.counter, sequence, frame)
        self.requests.put_nowait(task)
        return self.counter

    def poll(self, block=False):
        if self.pending is None:
            return None
        start = time.monotonic()
        while True:
            try:
                result = (
                    self.responses.get(timeout=0.2)
                    if block
                    else self.responses.get_nowait()
                )
                break
            except queue.Empty:
                if not self.process.is_alive():
                    raise RuntimeError("Slow worker exited unexpectedly")
                if not block:
                    return None
                if time.monotonic() - start > self.result_timeout:
                    raise TimeoutError("Slow worker result timed out")
        if "error" in result:
            raise RuntimeError(result["error"])
        if (result["id"], result["sequence"], result["frame"]) != self.pending:
            raise RuntimeError("Stale or mismatched slow result")
        self.pending = None
        if getattr(self, "shared_pool", None) is not None:
            self.shared_pool.acknowledge()
            result["transport_diagnostics"] = dict(self.shared_pool.statistics)
        return result

    def close(self):
        if self.process.is_alive() and self.pending is None:
            try:
                self.requests.put(None, timeout=1)
                self.process.join(timeout=10)
            except queue.Full:
                pass
        if self.process.is_alive():
            self.process.terminate()
        self.process.join(timeout=10)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        for q in (self.requests, self.responses):
            q.cancel_join_thread()
            q.close()
        if self.shared_pool is not None:
            self.shared_pool.close()


class ThreadSlowPlusWorker(SlowPlusWorker):
    """Explicit same-GPU mode; only warmed fast graphs replay concurrently."""

    def __init__(self, **kwargs):
        self.immutable_requests = kwargs.pop("immutable_requests", False)
        self.shared_pool = None
        self.result_timeout = 900 if kwargs.get("qwen_backend") == "compile" else 180
        self.requests, self.responses, ready = (
            queue.Queue(1),
            queue.Queue(1),
            queue.Queue(1),
        )
        self.pending = None
        self.counter = 0
        self.process = threading.Thread(
            target=_stream_worker,
            args=(self.requests, self.responses, ready, kwargs),
            daemon=True,
        )
        self.process.start()
        status = ready.get(timeout=180)
        if "error" in status:
            raise RuntimeError(status["error"])

    def submit(self, sequence, frame, image, language, slots):
        if not self.immutable_requests:
            return super().submit(sequence, frame, image, language, slots)
        if self.pending is not None:
            raise RuntimeError("Only one slow task may be in flight")
        from inference.cuda_jpeg_reader import CudaRGB

        # Reader-owned CUDA frames cannot be overwritten; PNG already retains
        # its immutable CPU pixels. Mutable callers still get detached storage.
        if isinstance(image, CudaRGB):
            snapshot = image
        else:
            snapshot = image.copy()
            snapshot.flags.writeable = False
        detached_slots = _immutable_slots(slots, retain_cuda=True)
        self.counter += 1
        task = dict(
            id=self.counter,
            sequence=sequence,
            frame=frame,
            image=snapshot,
            language=language,
            slots=detached_slots,
        )
        self.requests.put_nowait(task)
        self.pending = (self.counter, sequence, frame)
        return self.counter

    def close(self):
        if self.pending is not None and self.process.is_alive():
            self.poll(block=True)
        if self.process.is_alive():
            self.requests.put(None, timeout=1)
            self.process.join(timeout=30)
        if self.process.is_alive():
            raise RuntimeError("Slow thread did not shut down")
