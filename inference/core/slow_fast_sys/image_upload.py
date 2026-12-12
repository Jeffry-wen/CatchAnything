"""Owned, reusable uint8 staging for sequential CUDA image inference."""

import numpy as np
import torch


class ImageUploader:
    def __init__(self, device):
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Pinned image upload requires a CUDA device")
        self.host = None
        self.device_bytes = None
        self.finished = None

    def __call__(self, image):
        pixels = self.upload_bytes(image)
        with torch.cuda.device(self.device):
            result = pixels.permute(2, 0, 1).to(
                dtype=torch.float32, memory_format=torch.contiguous_format
            )
            self.mark_consumed()
        return result

    def upload_bytes(self, image):
        """Borrow HWC CUDA bytes; caller must mark_consumed after last GPU read."""
        from inference.cuda_jpeg_reader import CudaRGB

        if isinstance(image, CudaRGB):
            if image.pixels.device != self.device:
                raise ValueError("CUDA RGB and fast tracker must use the same GPU")
            stream = torch.cuda.current_stream(self.device)
            stream.wait_event(image.ready)
            image.pixels.record_stream(stream)
            return image.pixels
        arr = np.asarray(image, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected RGB HxWx3 image, got {arr.shape}")
        # Protect both staging buffers even if the next call uses another stream.
        if self.finished is not None:
            self.finished.synchronize()
        with torch.cuda.device(self.device):
            if self.host is None or tuple(self.host.shape) != arr.shape:
                self.host = torch.empty(arr.shape, dtype=torch.uint8, pin_memory=True)
                self.device_bytes = torch.empty(
                    arr.shape, dtype=torch.uint8, device=self.device
                )
            np.copyto(self.host.numpy(), arr)
            self.device_bytes.copy_(self.host, non_blocking=True)
        return self.device_bytes

    def mark_consumed(self):
        with torch.cuda.device(self.device):
            if self.finished is None:
                self.finished = torch.cuda.Event()
            self.finished.record(torch.cuda.current_stream(self.device))
