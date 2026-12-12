<h1 align="center">🎯 CatchAnything</h1>

<p align="center">
  <strong>Fast Tracking Meets Sparse Memory-Guided MLLM Grounding<br>for Vision-Language Tracking</strong>
</p>

<p align="center">
  <a href="https://jeffry-wen.github.io/CatchAnything/"><img alt="Project Page" src="https://img.shields.io/badge/Project_Page-155EEF?style=for-the-badge&amp;logo=githubpages&amp;logoColor=white"></a>
  <a href="#downloads"><img alt="Model Download – Coming Soon" src="https://img.shields.io/badge/Model_Download-Coming_Soon-176B87?style=for-the-badge&amp;labelColor=163458&amp;logo=huggingface&amp;logoColor=FFD54A"></a>
  <a href="https://arxiv.org/abs/2612.09833"><img alt="Paper on arXiv" src="https://img.shields.io/badge/arXiv-2612.09833-B31B1B?style=for-the-badge&amp;logo=arxiv&amp;logoColor=white"></a>
</p>

<p align="center">
  <a href="#deploy-with-codex"><strong>🤖 Deploy with Codex</strong></a> ·
  <a href="docs/INSTALL.md">Installation</a> ·
  <a href="#quick-start-your-own-video">Quick Start</a> ·
  <a href="docs/INFERENCE.md">Inference Protocol</a> ·
  <a href="docs/REPRODUCIBILITY.md">Reproduction</a> ·
  <a href="#citation">Citation</a>
</p>

CatchAnything tracks a target from a natural language description without an initial bounding box. The **Local Tracker** follows the target frame by frame while the **Semantic Grounder** periodically checks its location using the **Hierarchical Memory Bank**. **Catch-Up Replay** brings delayed predictions to the current frame.

## 📣 News

- **2026-12-11** · Initial inference release for **CatchAnything** (single GPU) and **CatchAnything-Accelerate** (dual GPU, TensorRT). Training code will follow.

## 🛰️ Inference modes

| Model | CLI profile | GPUs | Local Tracker | Semantic Grounder |
|---|---|---:|---|---|
| CatchAnything | `single_gpu` | 1 | PyTorch | BF16 with visual feature caching |
| CatchAnything-Accelerate | `dual_gpu_trt` | 2 | TensorRT | TensorRT prefill with native visual encoding and cached decoding |

Both modes use the same weights. See the [inference settings](docs/INFERENCE.md) for differences in initialization and replay.

<a name="downloads"></a>

## 📦 Downloads

| Artifact | Download | Local destination |
|---|---|---|
| Model weights | **Coming soon** | `weights/` |
| Environment image | **Coming soon** | `environment/catchanything.sif` |

See the [installation guide](docs/INSTALL.md) for the directory structure and container setup.

<a name="deploy-with-codex"></a>

## 🤖 Deploy with Codex

Paste this prompt into Codex on your GPU machine. Include a local video path and a target description, such as *“Track the cyclist in the yellow jacket who passes the bus.”*

```text
Set up CatchAnything on this machine and run a tracking demo.
Use the current CatchAnything checkout or clone the main branch of
https://github.com/Jeffry-wen/CatchAnything into a new directory.

Read README.md and docs/INSTALL.md. Check Linux, the NVIDIA driver,
available GPU memory and disk space. Use one idle GPU and the
single_gpu profile. Create an isolated Python 3.10 environment,
run bash scripts/install.sh, then run python -m unittest discover -s tests.

Check weights/ first. If weights are missing and configs/downloads.json
has a published repository and pinned revision, run
python scripts/download_assets.py --artifact weights
If the download is pending, ask me for the weight bundle.
Verify it with python scripts/verify_assets.py --root weights.

Ask for my video and target description if missing. Follow Quick Start
to prepare the video. Run python -m inference.run with --check-only,
then track with --max-frames 180 and no initial box. Use separate new
output directories for preflight and tracking. Validate the tracking
run with scripts/validate_run.py --run and check that initialized is 1.
Render the annotated MP4 and confirm it plays. Report the commands,
checks that passed, any blockers and the output path.
```

**Want the accelerated version?** Add *“After the single-GPU demo works, build the TensorRT engines on this machine and run the same clip with `dual_gpu_trt` on two idle GPUs.”*

## 🛠️ Installation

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

<a name="quick-start-your-own-video"></a>

## 🎬 Quick start: your own video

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

## ⚡ Dual-GPU accelerated inference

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

## 📊 Benchmark evaluation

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

See the [dataset guide](docs/DATASETS.md) for evaluation protocols and the [reproduction notes](docs/REPRODUCIBILITY.md) for timing and validation details.

## 🗂️ Repository layout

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

<a name="citation"></a>

## 📚 Citation

```bibtex
@article{wen2026catchanything,
  title={CatchAnything: Fast Tracking Meets Sparse Memory-Guided MLLM Grounding for Vision-Language Tracking},
  author={Wen, Jiawen and Rong, Shuo and Zhang, Tianran and Wang, Shihao and Sun, Penglei and Song, Wenxuan and Guo, Zhuoning and Wei, Zhihao and Zhang, Henghua and Li, Haoang and others},
  journal={arXiv preprint arXiv:2612.09833},
  year={2026}
}
```

## 📄 License

Project code follows the included [LICENSE](LICENSE). Dependencies and pretrained weights retain their own terms; see [THIRD_PARTY.md](THIRD_PARTY.md). A code license does not relicense the datasets or model artifacts.
