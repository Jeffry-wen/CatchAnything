# CatchAnything

**Fast Tracking Meets Sparse Memory-Guided MLLM Grounding for Vision-Language Tracking**

[Paper](https://arxiv.org/abs/2612.09833) · [Project page](https://jeffry-wen.github.io/CatchAnything/) · [Installation](docs/INSTALL.md) · [Inference protocol](docs/INFERENCE.md) · [Reproduction](docs/REPRODUCIBILITY.md)

CatchAnything combines a **Local Tracker**, an asynchronous **Semantic Grounder**, a **Hierarchical Memory Bank**, and **Catch-Up Replay**. It tracks the target described in natural language; no initial ground-truth bounding box is supplied to the model.

## News

- **2026-12-11** · Initial inference release for **CatchAnything** (single GPU) and **CatchAnything-Accelerate** (dual GPU, TensorRT). Training code will follow separately. Weight and environment downloads are placeholders until the release artifacts are published.

## Release scope

| Paper name | CLI profile | GPUs per sequence | Local Tracker | Semantic Grounder |
|---|---|---:|---|---|
| CatchAnything | `single_gpu` | 1 | PyTorch, `torch.compile` + CUDA Graph | Native BF16, memory visual-feature cache |
| CatchAnything-Accelerate | `dual_gpu_trt` | 2 | TensorRT + CUDA Graph | TensorRT language-model prefill; native visual encoding and cached decode |

These are the evaluated deployment configurations, **not a TensorRT-only controlled ablation**. They share model weights but also differ in startup execution and replay resources. See the complete [parameter table](docs/INFERENCE.md).

## Installation and downloads

Linux, Python 3.10, an NVIDIA CUDA GPU, and the pinned CUDA 12.8 PyTorch stack are required. The reference hardware is RTX 5090 (32 GB). A supported NVIDIA driver and enough CPU RAM for original-resolution history are required; memory use grows with image size.

```bash
# Run from this repository's root.
conda create -n catchanything python=3.10 -y
conda activate catchanything
bash scripts/install.sh
```

For dual-GPU TensorRT, additionally run:

```bash
python -m pip install -r inference/requirements-tensorrt.txt
```

| Artifact | Download | Local destination |
|---|---|---|
| Inference weights | `https://huggingface.co/<organization>/CatchAnything` (**placeholder**) | `weights/` |
| Validated environment image | `https://huggingface.co/<organization>/CatchAnything-Environment` (**placeholder**) | `environment/catchanything.sif` |

The placeholder URLs are intentionally **not presented as working downloads**. Once published, fill the repository ID and immutable revision in `configs/downloads.json`, then run `python scripts/download_assets.py --artifact weights`. See [installation](docs/INSTALL.md) for the full directory structure and container alternative. Asset checksums are already pinned in `inference/releases/`; mismatched weights fail before inference.

## Quick start: your own video

After installing the environment and weights:

```bash
python -m inference.tools.prepare_video \
  --video /path/to/video.mp4 \
  --language "the person in a red jacket carrying a black backpack" \
  --output data/demo

# CatchAnything: one GPU, no TensorRT required.
python -m inference.run --profile single_gpu \
  --dataset frames --dataset-root data/demo --gpus 0 --output outputs/demo

python -m inference.tools.render --run outputs/demo --output outputs/demo.mp4
```

Or supply `data/demo/frames/00000001.jpg`, `00000002.jpg`, ... and `data/demo/language.txt` directly. The decoded video FPS is saved for visualization; inference processes every frame without pacing. This release uses the known sequence length for its grounding interval. It is an offline streaming benchmark implementation, not a camera protocol with unknown future length.

## Dual-GPU accelerated inference

Build engines on the destination GPU/software stack from a successful native reference run. Use a reference with a valid localization on its very first frame. Do not reuse engines from a different GPU, TensorRT version or checkpoint.

```bash
CUDA_VISIBLE_DEVICES=0 python -m inference.tools.build_fast \
  --reference-run outputs/demo --output-dir weights/engines/local_tracker
CUDA_VISIBLE_DEVICES=0 python -m inference.tools.export_qwen \
  --reference-run outputs/demo --output weights/engines/semantic_grounder/prefill.onnx
CUDA_VISIBLE_DEVICES=0 python -m inference.tools.build_qwen \
  --onnx weights/engines/semantic_grounder/prefill.onnx \
  --min-sequence 256 --max-sequence 2048

python -m inference.run --profile dual_gpu_trt \
  --dataset frames --dataset-root data/demo --gpus 0,1 --output outputs/demo_accelerate
```

Engine builders record checkpoint hashes, numerical differences and hardware metadata. A one-input export check is not a full tracking-accuracy evaluation. Prefill inputs outside the engine profile fall back to native execution and are counted.

## Benchmark evaluation

Prepare the official dataset splits as described in [datasets](docs/DATASETS.md). All examples use language-only initialization.

```bash
# Preflight checks: dataset and full model hashes; no CUDA inference.
python -m inference.run --profile single_gpu --dataset tnl2k \
  --dataset-root data/TNL2K/test --gpus 0 --output outputs/preflight --check-only

# Full TNL2K benchmark, eight independent single-GPU workers.
python -m inference.run --profile single_gpu --dataset tnl2k \
  --dataset-root data/TNL2K/test --gpus 0,1,2,3,4,5,6,7 --output outputs/tnl2k

# LaSOT, four independent dual-GPU pairs.
python -m inference.run --profile dual_gpu_trt --dataset lasot \
  --dataset-root data/LaSOT --gpus 0,1,2,3,4,5,6,7 --output outputs/lasot_accelerate
```

Use a new output directory for every run. After a run completes, verify its settings and raw outputs with `python scripts/validate_run.py --run outputs/tnl2k`. A smoke test can add `--max-sequences 1 --max-frames 180`; it is not a full-benchmark score. Defaults preserve the original full sequence length for scheduling, even during a short test.

Outputs include raw XYWH predictions (`*.boxes.txt`), measured frame times, startup/grounding/replay events, `result.json`, `metrics.json`, `performance.json`, effective settings, and model identities. Raw predictions never have their first frame replaced by GT. On TNL2K, LaSOT, LaSOT-ext and OTB99-Lang, default scoring uses the MVLM convention. **Only the scoring copy uses GT on the first frame.** WebUOT and WebUAV use dataset-specific MMOT scoring, and MGIT test scores require the official server. On annotated datasets, choose `--scoring-protocol strict-nl` to also score the actual initial prediction. These two scoring protocols must not be mixed in a comparison.

## Paper results

The values below are historical results reported in the paper, not newly measured scores from this packaging check. Asynchronous request arrival times can change trajectories across machines and repeated runs. Repeat evaluations and report the aggregation rule, hardware and concurrency.

| Method | LaSOT AUC (%) | H100 FPS | RTX 5090 FPS |
|---|---:|---:|---:|
| CatchAnything | 63.71 | 147.32 | 97.37 |
| CatchAnything-Accelerate | 63.60 | 207.05 | 174.07 |

The dual-GPU accuracy run used the default threshold of 0.75. For the separate RTX 5090 speed setting, pass `--instant-threshold 0.6`. The two numbers describe different runs. [Reproduction notes](docs/REPRODUCIBILITY.md) document the timing definitions, configuration differences and release validation.

## Repository layout

```text
inference/
  models/             Local Tracker / Semantic Grounder services and backends
  system/             startup, asynchronous scheduling, memory and replay takeover
  core/               model definitions and checkpoint-compatible runtime utilities
  evaluation/         dataset adapters, scoring, raw result export
  tools/              video preparation/rendering and TensorRT engine builders
  releases/           pinned model file hashes
  run.py              public entry for both deployment modes
configs/              download configuration
scripts/              installation, asset download/verification/packaging
third_party/          required vendored runtime and license notices
tests/               causal-policy, evaluation and release checks
docs/                installation, deployment and reproducibility details
```

Training code and training-data construction are planned for a later release. The initial repository does not include datasets, checkpoints, generated engines, private paths or experiment queues. Some tensor/configuration field names are retained solely for compatibility with the released weights; they do not define additional public variants.

## Citation

```bibtex
@article{wen2026catchanything,
  title={CatchAnything: Fast Tracking Meets Sparse Memory-Guided MLLM Grounding for Vision-Language Tracking},
  author={Wen, Jiawen and Rong, Shuo and Zhang, Tianran and Wang, Shihao and Sun, Penglei and Song, Wenxuan and Guo, Zhuoning and Wei, Zhihao and Zhang, Henghua and Li, Haoang and others},
  journal={arXiv preprint arXiv:2612.09833},
  year={2026}
}
```

## License

Project code follows the included [LICENSE](LICENSE). Dependencies and pretrained weights retain their own terms; see [THIRD_PARTY.md](THIRD_PARTY.md). A code license does not relicense the datasets or model artifacts.
