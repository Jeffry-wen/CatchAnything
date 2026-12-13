# Reproduction and validation

## What is fixed

Both deployment modes use the same Local Tracker and Semantic Grounder tensor identities. The Local Tracker checkpoint SHA256 is `5368c7403a65b46820364e28f50c20f2dab699eeba77a9cc516dfe2124c5eec7`. The Grounder's learned tensor file SHA256 is `e5d672cfa20bb38c5ee2797dcb727bcb743cd113943821e36833c13d522b9cc1`. All base shards, processor files and configurations are additionally pinned in `inference/releases/`; checking just the small learned tensor file is insufficient.

## Runtime behavior

The tracker applies eligible corrections when grounding results arrive. Frame decoding, GPU load and scheduling can affect the delivery frame and subsequent predictions.

Each run records the dataset split and scoring protocol. A frame limit preserves the grounding schedule based on the original sequence length.

## Timing

- Stream FPS = total processed streaming frames / summed streaming wall time. It excludes weight loading, graph compilation, initial successful localization and EOF drain. Later startup confirmations are counted in streaming time.
- End-to-end FPS additionally includes initial localization and final waiting; still excludes process setup/loading/compilation and video extraction.
- P95/P99 use measured per-output wall intervals, including the assigned startup wait. They are not CUDA kernel-only timing percentiles.
- Multi-worker FPS is a per-sequence aggregate, not the sum of all GPU worker throughput.
- A benchmark running eight workers is not directly comparable to a dedicated, single-sequence speed measurement with no resource competition.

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

See the [validation record](validation.json) for the environment, backend checks and prediction comparisons.
