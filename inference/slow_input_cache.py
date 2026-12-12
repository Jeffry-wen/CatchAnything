"""Bounded GPU copies of immutable CPU memory crops, without model caching."""

import torch


class MemoryUploadCache:
    def __init__(self):
        self.entries = {}
        self.stats = dict(hits=0, misses=0, bytes_saved=0)

    def move(self, batch, device, sources):
        other = {
            k: (v.to(device=device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch.items()
            if k != "memory_pixel_values"
        }
        pixels = batch["memory_pixel_values"]
        if sources is None or not sources:
            self.entries.clear()
            other["memory_pixel_values"] = pixels.to(device=device, non_blocking=True)
            return other
        if len(sources) > 6 or sum(x.shape[0] for x in sources) != pixels.shape[0]:
            raise ValueError("Memory crop layout mismatch")
        chunks = []
        current = {}
        for cpu in sources:
            prior = self.entries.get(id(cpu))
            if (
                prior is not None
                and prior[0] is cpu
                and prior[1].device == torch.device(device)
            ):
                gpu = prior[1]
                self.stats["hits"] += 1
                self.stats["bytes_saved"] += cpu.numel() * cpu.element_size()
            else:
                gpu = cpu.to(device=device, non_blocking=True)
                self.stats["misses"] += 1
            current[id(cpu)] = (cpu, gpu)
            chunks.append(gpu)
        self.entries = current
        other["memory_pixel_values"] = torch.cat(chunks, dim=0)
        return other
