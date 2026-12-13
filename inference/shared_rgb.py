"""Bounded RGB shared storage, owned by the parent of one pending request.

The parent may evict only between acknowledged requests. The child closes its
attachments before replying; it never unlinks parent-owned segments.
"""

import copy
import time
from multiprocessing.shared_memory import SharedMemory
import numpy as np


class SharedRGBPool:
    def __init__(self, capacity=7, recycle=False):
        self.capacity = capacity
        self.recycle = recycle
        self.free = []
        self.entries = {}
        self.inflight = False
        self.statistics = dict(
            writes=0, cache_hits=0, bytes_written=0, requests=0, pack_seconds=0.0
        )
        self.statistics.update(
            allocations=0, recycled_segments=0, identity_hits=0, identity_bytes_saved=0
        )

    def pack(self, image, slots, sequence):
        started = time.perf_counter()
        if self.inflight:
            raise RuntimeError("Shared images cannot change before acknowledgement")
        if len(slots) > self.capacity - 1:
            raise ValueError("Too many memory slots")
        # Stable bank keys identify immutable pixels, independently of metadata.
        keys = [
            ("memory", sequence, getattr(s, "image_cache_key", None))
            if s is not None
            else None
            for s in slots
        ]
        # Unknown identities must never reuse an earlier image snapshot.
        for i, slot in enumerate(slots):
            if slot is not None and keys[i][-1] is None:
                keys[i] = ("uncached", i, self.statistics["requests"])
        current = ("current",)
        keep = {k for k in keys if k is not None} | {current}
        for key in list(self.entries):
            if key not in keep:
                self._retire(key)

        identities = {}

        def put(key, pixels, overwrite=False):
            entry = self.entries.get(key)
            if entry is not None and not overwrite:
                self.statistics["cache_hits"] += 1
                identities[id(pixels)] = entry[1]
                return entry[1]
            arr = np.asarray(pixels, dtype=np.uint8)
            if arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError("Shared images must be HWC RGB uint8")
            if entry is not None and tuple(entry[1]["shape"]) != arr.shape:
                self._retire(key)
                entry = None
            if entry is None:
                match = next(
                    (i for i, shm in enumerate(self.free) if shm.size == arr.nbytes),
                    None,
                )
                if match is not None:
                    shm = self.free.pop(match)
                    self.statistics["recycled_segments"] += 1
                else:
                    # Bound live segments even while replacing a different size.
                    if len(self.entries) + len(self.free) >= self.capacity:
                        unused = self.free.pop()
                        unused.close()
                        unused.unlink()
                    shm = SharedMemory(create=True, size=arr.nbytes)
                    self.statistics["allocations"] += 1
                descriptor = dict(name=shm.name, shape=arr.shape, dtype="uint8")
                entry = (shm, descriptor)
                self.entries[key] = entry
            np.copyto(np.ndarray(arr.shape, dtype=np.uint8, buffer=entry[0].buf), arr)
            self.statistics["writes"] += 1
            self.statistics["bytes_written"] += arr.nbytes
            identities[id(pixels)] = entry[1]
            return entry[1]

        descriptors = []
        detached = []
        for slot, key in zip(slots, keys):
            if slot is None:
                detached.append(None)
                descriptors.append(None)
            else:
                # Exclude image buffers from deepcopy, including lazy CUDA RGB.
                pixels = slot.image_rgb
                item = copy.deepcopy(slot, {id(pixels): None})
                item.image_rgb = None
                detached.append(item)
                descriptors.append(put(key, pixels))
        image_descriptor = identities.get(id(image)) if self.recycle else None
        if image_descriptor is None:
            image_descriptor = put(current, image, overwrite=True)
        else:
            self.statistics["identity_hits"] += 1
            self.statistics["identity_bytes_saved"] += int(
                np.prod(image_descriptor["shape"])
            )
        # Recycle only within this request: no unbounded retained old resolutions.
        for shm in self.free:
            shm.close()
            shm.unlink()
        self.free.clear()
        assert len(self.entries) <= self.capacity
        self.inflight = True
        self.statistics["requests"] += 1
        self.statistics["pack_seconds"] += time.perf_counter() - started
        return image_descriptor, detached, descriptors

    def acknowledge(self):
        self.inflight = False

    def _release(self, key):
        shm, _ = self.entries.pop(key)
        shm.close()
        shm.unlink()

    def _retire(self, key):
        if self.recycle:
            shm, _ = self.entries.pop(key)
            self.free.append(shm)
        else:
            self._release(key)

    def close(self):
        # Caller must stop/join its consumer first, including on exceptions.
        for key in list(self.entries):
            self._release(key)
        for shm in self.free:
            shm.close()
            shm.unlink()
        self.free.clear()
        self.inflight = False


def attach_task(task):
    """Return read-only NumPy views and handles for one descriptor-only task."""
    handles = []

    def attach(descriptor):
        shm = SharedMemory(name=descriptor["name"])
        handles.append(shm)
        arr = np.ndarray(descriptor["shape"], dtype=np.uint8, buffer=shm.buf)
        arr.flags.writeable = False
        return arr

    try:
        task["image"] = attach(task.pop("shared_image"))
        for slot, descriptor in zip(task["slots"], task.pop("shared_slots")):
            if slot is not None:
                slot.image_rgb = attach(descriptor)
        return handles
    except BaseException:
        for handle in handles:
            handle.close()
        raise
