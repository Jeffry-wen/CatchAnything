# Reproduction and validation

## What is fixed

Both deployment modes use the same Local Tracker and Semantic Grounder tensor identities. The Local Tracker checkpoint SHA256 is `653df8765c047a118bcd1dade426ace9d5c8157d380592c7b36a390d5e7879ea`. The Grounder's learned tensor file SHA256 is `e5d672cfa20bb38c5ee2797dcb727bcb743cd113943821e36833c13d522b9cc1`. All base shards, processor files and configurations are additionally pinned in `inference/releases/`; checking just the small learned tensor file is insufficient.

Public profiles preserve the measured model forward, normalization, decoding, memory selection, startup, scheduling, replay and current-frame gating. This cleanup relocates modules and replaces private experiment names/launchers with the paper names. It is not a retraining or architecture change. The original model/schema fields required to load the checkpoint remain serialization-compatible.

## What a repeat may change

These are genuinely asynchronous runs. Decoder speed, compilation caches, CPU scheduling, concurrent GPU jobs and hardware alter the delivery frame of the same semantic request. That changes what is replayed and when correction is applied. Therefore matching assets and policy does not imply bit-identical full trajectories or an exact reproduction of a selected best AUC. Report per-run results (preferably three repetitions), mean/spread and whether a cited score is the best or mean. AUC differences should not be attributed solely to TensorRT numerical precision without controlling delivery timing.

Do not tune the model on the benchmark test results. Dataset split definitions and score conventions are recorded with the output. The full original sequence length determines the grounding schedule; clipping a sequence for a smoke test preserves that original scheduling length.

## Timing

- Stream FPS = total processed streaming frames / summed streaming wall time. It excludes weight loading, graph compilation, initial successful localization and EOF drain. Later startup confirmations are counted in streaming time.
- End-to-end FPS additionally includes initial localization and final waiting; still excludes process setup/loading/compilation and video extraction.
- P95/P99 use measured per-output wall intervals, including the assigned startup wait. They are not CUDA kernel-only timing percentiles.
- Multi-worker FPS is a per-sequence aggregate, not the sum of all GPU worker throughput.
- A benchmark running eight workers is not directly comparable to a dedicated, single-sequence speed measurement with no resource competition.

The paper's displayed AUC and FPS are historical measurements; they need not come from the same run. The accelerated 0.75 accuracy setting and the later 0.6 timing setting are both identified in `docs/INFERENCE.md`. Keep that distinction when reporting paired accuracy/latency numbers.

## Checks

```bash
python -m unittest discover -s tests
python scripts/verify_assets.py --root weights
python -m inference.run --profile single_gpu --dataset tnl2k \
  --dataset-root data/TNL2K/test --gpus 0 --output outputs/smoke \
  --max-sequences 1 --max-frames 180
```

The release validation record is `docs/validation.json`. Short runs establish import, asset, initialization, decoder/backend, cache, replay and output integrity. They are not substitutes for a new full-benchmark reproduction. TensorRT builds are environment-specific; validate engine metadata and run the tracking benchmark after rebuilding.

### Repeating the release checks

Run each profile on the first two TNL2K sequences with a 180-frame cap after building the engines. Use new output paths for each repeat.

```bash
python -m inference.run --profile single_gpu --dataset tnl2k \
  --dataset-root data/TNL2K/test --gpus 0 --output outputs/check_single \
  --max-sequences 2 --max-frames 180
python scripts/validate_run.py --run outputs/check_single

python -m inference.run --profile dual_gpu_trt --dataset tnl2k \
  --dataset-root data/TNL2K/test --gpus 0,1 --output outputs/check_dual \
  --max-sequences 2 --max-frames 180
python scripts/validate_run.py --run outputs/check_dual
```

The validator checks the recorded weight identities, backend, history and replay settings, takeover threshold, per-frame timing coverage and raw prediction hashes. It reports the count of successfully initialized sequences separately. A complete run can contain genuine localization failures. Use `scripts/verify_assets.py` to check the model files themselves.

The regression tests also compare 12 deterministic traces against signatures recorded from the original evaluation implementations. Each trace uses synthetic model outputs for 180 frames, an eight-frame response delay, one of three main confidence values (0.2, 0.6, 0.95), and a valid or invalid first localization. They compare predictions, request timing and slot frame IDs, startup and takeover decisions. They substitute the model services and memory feature extraction. The GPU checks exercise the real networks separately. These tests do not prove numerical identity of all model outputs.

A cold Python environment was not rebuilt for this check. The isolated checkout used the existing CUDA environment with offline model loading, freshly extracted pinned tracker source and a relocated weight bundle. Generated TensorRT engines were validated on the build GPU type. See [the validation record](validation.json) for scope and measured numerical differences.

### Observed packaging differences

On the two short TNL2K excerpts, the native checks before and after relocation produced identical boxes on all 360 frames. The accelerated checks used the evaluation engines first and locally rebuilt engines on repeat. Both initial boxes matched exactly. Across all 360 frames, the mean IoU between the two accelerated predictions was 0.9746, with a minimum of 0.6142. The corresponding short-run AUC values were 80.42% and 80.49%. This measures repeatability on two excerpts only. Engine tactics and asynchronous delivery can both vary, so these checks do not isolate their individual effects.
