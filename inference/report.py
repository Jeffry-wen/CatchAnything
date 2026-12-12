"""Summarize measured runtime and call counts without changing raw predictions."""

import json
from pathlib import Path
import numpy as np
from inference.common import atomic_json


def summarize(output):
    output = Path(output)
    metrics = json.loads((output / "metrics.json").read_text())
    rows = json.loads((output / "results.json").read_text())
    bundle = json.loads((output / "result.json").read_text())
    times = [t for sequence in bundle["sequences"] for t in sequence["frame_seconds"]]
    if len(times) != metrics["frames"] or not all(
        np.isfinite(t) and t > 0 for t in times
    ):
        raise ValueError("Incomplete per-frame measured timings")
    initial_calls = 0
    for path in (output / "sequences").rglob("*.initialization.jsonl"):
        initial_calls += sum(
            json.loads(line).get("slow_call", True) for line in path.open()
        )
    calls = initial_calls + sum(
        row.get("startup_extra_calls", 0) + row.get("submissions", 0) for row in rows
    )
    result = dict(
        sequences=metrics["sequences"],
        frames=metrics["frames"],
        metrics=metrics["metrics"],
        stream_fps=metrics["stream_fps"],
        including_initialization_and_eof_fps=metrics[
            "including_initialization_and_eof_fps"
        ],
        frame_latency_p99_ms=float(np.percentile(times, 99) * 1000),
        frame_latency_p95_ms=float(np.percentile(times, 95) * 1000),
        slow_calls=calls,
        slow_calls_per_100_frames=100 * calls / len(times),
        slow_calls_definition="initial attempts + startup confirmations + ordinary requests; warmup excluded",
        timing_definition="measured output intervals with initialization assigned to its frame; EOF drain separate",
        raw_first_frame_gt_replaced=bundle["first_frame_gt_replaced"],
    )
    if result["raw_first_frame_gt_replaced"]:
        raise ValueError("Raw predictions must retain the actual first localization")
    atomic_json(output / "performance.json", result)
    return result
