import hashlib, json, time
from pathlib import Path
import torch


def fingerprint(tensor):
    if tensor is None:
        return None
    if tensor.device.type != "cpu":
        raise ValueError("Cache keys must be built from CPU inputs before H2D")
    x = tensor.detach().contiguous()
    h = hashlib.sha256()
    h.update(str((tuple(x.shape), str(x.dtype))).encode())
    h.update(x.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def clone_features(x):
    if torch.is_tensor(x):
        return x.detach().clone()
    if isinstance(x, (list, tuple)):
        return type(x)(clone_features(v) for v in x)
    raise TypeError(type(x))


def nbytes(x):
    if torch.is_tensor(x):
        return x.numel() * x.element_size()
    return sum(nbytes(v) for v in x)


def assert_equal(a, b):
    if torch.is_tensor(a):
        if not torch.equal(a, b):
            raise RuntimeError("Cached and fresh visual features differ")
    else:
        if len(a) != len(b):
            raise RuntimeError("Feature length mismatch")
        for x, y in zip(a, b):
            assert_equal(x, y)


class MemoryFeatureCache:
    def __init__(self, verify=False, max_bytes=64 * 1024 * 1024):
        from collections import OrderedDict

        self.verify = verify
        self.max_bytes = max_bytes
        self.entries = OrderedDict()
        self.current = None
        self.memory_pixels = None
        self.memory_grid = None
        self.stats = dict(
            hits=0, misses=0, bypass=0, verified_hits=0, key_seconds=0.0, cached_bytes=0
        )

    def before_move(self, batch):
        start = time.perf_counter()
        p = batch.get("memory_pixel_values")
        g = batch.get("memory_grid_hws")
        self.current = None
        if p is not None and p.numel():
            sizes = [int(h * w) for h, w in g.tolist()]
            if sum(sizes) != len(p):
                raise ValueError("Memory patch layout mismatch")
            self.sizes = sizes
            self.current = [
                (fingerprint(x), fingerprint(y)) for x, y in zip(p.split(sizes), g)
            ]
        self.stats["key_seconds"] += time.perf_counter() - start

    def after_move(self, batch):
        self.memory_pixels = batch.get("memory_pixel_values")
        self.memory_grid = batch.get("memory_grid_hws")

    def extract(self, original, pixels, grid):
        if (
            self.current is None
            or pixels is not self.memory_pixels
            or grid is not self.memory_grid
        ):
            self.stats["bypass"] += 1
            return original(pixels, grid)
        context = (
            str(pixels.device),
            str(pixels.dtype),
            torch.is_autocast_enabled("cuda"),
            str(torch.get_autocast_dtype("cuda")),
        )
        keys = [(k, context) for k in self.current]
        missing = [i for i, k in enumerate(keys) if k not in self.entries]
        result = [None] * len(keys)
        for i, k in enumerate(keys):
            if k in self.entries:
                result[i] = clone_features(self.entries[k])
                self.entries.move_to_end(k)
                self.stats["hits"] += 1
        if missing:
            chunks = pixels.split(self.sizes)
            fresh = original(torch.cat([chunks[i] for i in missing]), grid[missing])
            if len(fresh) != len(missing):
                raise RuntimeError("Memory feature count mismatch")
            self.stats["misses"] += len(missing)
            for i, f in zip(missing, fresh):
                result[i] = f
        if self.verify and len(missing) < len(keys):
            assert_equal(result, original(pixels, grid))
            self.stats["verified_hits"] += 1
        for k, f in zip(keys, result):
            if k not in self.entries and nbytes(f) <= self.max_bytes:
                self.entries[k] = clone_features(f)
                self.stats["cached_bytes"] += nbytes(f)
            while self.stats["cached_bytes"] > self.max_bytes:
                _, old = self.entries.popitem(last=False)
                self.stats["cached_bytes"] -= nbytes(old)
        return result


def install(output, verify=False):
    from inference.models.slow_backend.runtime import SlowPlusRuntime

    oldinit = SlowPlusRuntime.__init__
    oldmove = SlowPlusRuntime._move_input_batch
    oldloc = SlowPlusRuntime.localize
    olddiag = SlowPlusRuntime.diagnostics

    def init(self, *args, **kwargs):
        oldinit(self, *args, **kwargs)
        self.memory_feature_cache = MemoryFeatureCache(verify=verify)
        original = self.model.extract_feature

        def extract(pixels, grid):
            if self.model.training or torch.is_grad_enabled():
                raise RuntimeError("Frozen inference-only feature cache")
            return self.memory_feature_cache.extract(original, pixels, grid)

        self.model.extract_feature = extract

    def move(self, batch):
        self.memory_feature_cache.before_move(batch)
        result = oldmove(self, batch)
        self.memory_feature_cache.after_move(result)
        return result

    def diag(self):
        return dict(
            olddiag(self), memory_visual_cache=dict(self.memory_feature_cache.stats)
        )

    def localize(self, *args, **kwargs):
        start = time.perf_counter()
        result = oldloc(self, *args, **kwargs)
        rec = dict(
            frame=kwargs.get("current_frame"),
            memory_slots=sum(x is not None for x in kwargs.get("memory_slots", [])),
            wall=time.perf_counter() - start,
            cache=dict(self.memory_feature_cache.stats),
            prediction=result.to_json(),
        )
        with (Path(output) / "memory_feature_cache.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        return result

    SlowPlusRuntime.__init__ = init
    SlowPlusRuntime._move_input_batch = move
    SlowPlusRuntime.localize = localize
    SlowPlusRuntime.diagnostics = diag
