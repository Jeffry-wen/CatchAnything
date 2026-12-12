"""Explicit, opt-in CPU scheduling for inference-owned threads only."""

import os
import sys
import math
from pathlib import Path


def configure(threads=0, affinity=None, switch_interval=None):
    if switch_interval is not None:
        if not math.isfinite(switch_interval) or switch_interval <= 0:
            raise ValueError("Python switch interval must be finite and positive")
        sys.setswitchinterval(switch_interval)
    if affinity:
        cpus = set()
        for part in affinity.split(","):
            ends = part.split("-")
            if len(ends) == 1:
                cpus.add(int(ends[0]))
            elif len(ends) == 2:
                cpus.update(range(int(ends[0]), int(ends[1]) + 1))
            else:
                raise ValueError("Invalid CPU affinity")
        if not cpus:
            raise ValueError("Empty CPU affinity")
        for task in Path("/proc/self/task").iterdir():
            try:
                os.sched_setaffinity(int(task.name), cpus)
            except ProcessLookupError:
                pass
    import torch

    if threads:
        torch.set_num_threads(threads)
    return dict(
        python_switch_interval=sys.getswitchinterval(),
        threads=torch.get_num_threads(),
        affinity=sorted(os.sched_getaffinity(0)),
    )


def pin_main_thread(function):
    """Scope placement to a tracking call; reader/worker creation stays unpinned."""
    from functools import wraps

    @wraps(function)
    def wrapped(runtime, *args, **kwargs):
        cpu = getattr(runtime, "fast_main_cpu", None)
        if cpu is None:
            return function(runtime, *args, **kwargs)
        previous = os.sched_getaffinity(0)
        if previous == {cpu}:
            runtime.main_thread_affinity = [cpu]
            return function(runtime, *args, **kwargs)
        try:
            os.sched_setaffinity(0, {cpu})
            runtime.main_thread_affinity = [cpu]
            return function(runtime, *args, **kwargs)
        finally:
            os.sched_setaffinity(0, previous)

    return wrapped


_background_affinity = None
_background_thread_masks = {}


def background_thread_initializer():
    """Reader threads may be created while the main thread is pinned."""
    if _background_affinity is not None:
        os.sched_setaffinity(0, _background_affinity)
        import threading

        _background_thread_masks[threading.current_thread().name] = sorted(
            os.sched_getaffinity(0)
        )


from contextlib import contextmanager


@contextmanager
def persistent_main_thread(cpu=None):
    global _background_affinity
    if cpu is None:
        yield
        return
    original = os.sched_getaffinity(0)
    previous_background = _background_affinity
    try:
        _background_affinity = tuple(original)
        os.sched_setaffinity(0, {cpu})
        yield
    finally:
        os.sched_setaffinity(0, original)
        _background_affinity = previous_background
