<h1 align="center">CatchAnything: Fast Tracking Meets Sparse Memory-Guided MLLM Grounding for Vision-Language Tracking</h1>

<p align="center">
  Jiawen&nbsp;Wen<sup>1</sup>, Shuo&nbsp;Rong<sup>1</sup>, Tianran&nbsp;Zhang<sup>1</sup>, Shihao&nbsp;Wang<sup>2</sup>, Penglei&nbsp;Sun<sup>1</sup>, Wenxuan&nbsp;Song<sup>1</sup>,<br>
  Zhuoning&nbsp;Guo<sup>1</sup>, Zhihao&nbsp;Wei<sup>3</sup>, Henghua&nbsp;Zhang<sup>3</sup>, Haoang&nbsp;Li<sup>1</sup>, Xiaowen&nbsp;Chu<sup>1,4</sup>
</p>

<p align="center">
  <sup>1</sup>&nbsp;The Hong Kong University of Science and Technology (Guangzhou)<br>
  <sup>2</sup>&nbsp;The Hong Kong Polytechnic University · <sup>3</sup>&nbsp;Baidu<br>
  <sup>4</sup>&nbsp;The Hong Kong University of Science and Technology
</p>

<p align="center">
  <picture>
    <source media="(max-width: 700px)" srcset="docs/affiliations/compact.png">
    <img src="docs/affiliations/row.png" width="778" alt="HKUST (Guangzhou), Baidu, The Hong Kong Polytechnic University, and HKUST">
  </picture>
</p>

<p align="center">
  <a href="https://jeffry-wen.github.io/CatchAnything/"><img alt="Project Page" src="https://img.shields.io/badge/Project_Page-155EEF?style=for-the-badge&amp;logo=githubpages&amp;logoColor=white"></a>
  <a href="https://huggingface.co/jeffry77/CatchAnything"><img alt="Model weights" src="https://img.shields.io/badge/Model_Weights-Hugging_Face-13795B?style=for-the-badge&amp;labelColor=163458&amp;logo=huggingface&amp;logoColor=FFD54A"></a>
  <a href="https://arxiv.org/abs/2612.09833"><img alt="Paper on arXiv" src="https://img.shields.io/badge/arXiv-2612.09833-B31B1B?style=for-the-badge&amp;logo=arxiv&amp;logoColor=white"></a>
</p>

<p align="center">
  <a href="#deploy-with-codex"><strong>🤖 Deploy with Codex</strong></a> ·
  <a href="docs/INSTALL.md">Installation</a> ·
  <a href="#quick-start-your-own-video">Quick Start</a> ·
  <a href="docs/INFERENCE.md">Inference Protocol</a> ·
  <a href="docs/REPRODUCIBILITY.md">Reproduction</a> ·
  <a href="#results">Results</a> ·
  <a href="#citation">Citation</a>
</p>

CatchAnything tracks a target from a natural language description without an initial bounding box. The **Local Tracker** follows the target frame by frame while the **Semantic Grounder** periodically checks its location using the **Hierarchical Memory Bank**. **Catch-Up Replay** brings delayed predictions to the current frame.

<p align="center">
  <a href="https://jeffry-wen.github.io/CatchAnything/assets/videos/showcase-lantern.mp4"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/showcase/lantern-still.webp">
    <img src="docs/showcase/lantern.webp" width="404" alt="LaSOT-ext. Tracking “yellow lantern flying in the sky with other lanterns”. Mean IoU 0.903.">
  </picture></a>&emsp;
  <a href="https://jeffry-wen.github.io/CatchAnything/assets/videos/showcase-seal.mp4"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/showcase/seal-still.webp">
    <img src="docs/showcase/seal.webp" width="404" alt="WebUOT-1M. Tracking “The seal chasing schools of fish”. Mean IoU 0.964.">
  </picture></a>
</p>

<p align="center">
  <a href="https://jeffry-wen.github.io/CatchAnything/assets/videos/showcase-bird.mp4"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/showcase/bird-still.webp">
    <img src="docs/showcase/bird.webp" width="404" alt="LaSOT. Tracking “bird colored in yellow and green walking on the top of a birdcage”. Mean IoU 0.934.">
  </picture></a>&emsp;
  <a href="https://jeffry-wen.github.io/CatchAnything/assets/videos/showcase-canopy.mp4"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/showcase/canopy-still.webp">
    <img src="docs/showcase/canopy.webp" width="404" alt="WebUAV-3M. Tracking “The cyan sedan under the tree is driving to the right”. Mean IoU 0.925.">
  </picture></a>
</p>

<p align="center">
  <sub>Blue boxes show predictions. Select a clip to watch it at full resolution.</sub><br>
  <a href="https://jeffry-wen.github.io/CatchAnything/#demos"><strong>More tracking examples ↗</strong></a>
</p>

## 📣 News

- **2026-12-12** · [Model weights and inference guide](https://huggingface.co/jeffry77/CatchAnything) are available for both deployment modes.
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
| Model weights | [Hugging Face](https://huggingface.co/jeffry77/CatchAnything) | `weights/` |

The Semantic Grounder is for **non-commercial research and evaluation only** under the [NVIDIA model license](https://huggingface.co/jeffry77/CatchAnything/blob/344dae9e0c85583f8f59ba42e90e21b960586293/semantic_grounder/LICENSE).

See the [installation guide](docs/INSTALL.md) for the directory structure and native environment setup.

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

If the weights are missing, run
python scripts/download_assets.py --artifact weights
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
python scripts/download_assets.py --artifact weights
python scripts/verify_assets.py --root weights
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

Or supply `data/demo/frames/00000001.jpg`, `00000002.jpg`, ... and `data/demo/language.txt` directly. The decoded video FPS is saved for visualization; inference processes every frame without pacing. It is an offline streaming benchmark implementation, not a camera protocol with unknown future length.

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

<a name="results"></a>

## 🏆 Experimental results

The two tables below reproduce the comparisons in our [paper](https://arxiv.org/pdf/2612.09833). All trackers start from a language description without an initial bounding box. Each dataset column reports **AUC / precision (P)** in percent. Higher is better for both metrics and FPS. **Bold** marks the best result and <ins>underlining</ins> marks the runner-up for each metric. A dash indicates an unreported result.

### Table 1 · Language-guided tracking

Accuracy was evaluated on one RTX 5090. We measured speed on LaSOT using one H100 or one RTX 5090.

| Method | Source | TNL2K | LaSOT | OTB99-Lang | TNLLT | H100<br>FPS ↑ | RTX 5090<br>FPS ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| JointNLT | CVPR2023 | 54.70 / 54.93 | 57.34 / 59.17 | 58.44 / 76.54 | 49.51 / 52.95 | 46.51 | 29.54 |
| UVLTrack-B | AAAI2024 | 54.82 / 56.61 | 57.30 / 60.21 | 60.97 / 77.06 | 48.46 / 53.27 | 68.42 | <ins>47.74</ins> |
| UVLTrack-L | AAAI2024 | 58.28 / 60.98 | 60.09 / 63.75 | 64.24 / 82.77 | 54.30 / 59.92 | 37.78 | 22.87 |
| QueryNLT | CVPR2024 | 53.30 / 53.00 | 54.20 / 55.00 | 61.20 / 81.00 | – | – | – |
| MambaVLT | CVPR2025 | 58.40 / 58.90 | 55.80 / 57.20 | 58.90 / 79.20 | – | – | – |
| SAVLT-B | TIP2025 | 54.78 / 57.00 | 61.53 / 65.65 | 57.01 / 75.33 | 52.35 / 58.12 | 56.95 | 34.80 |
| SAVLT-L | TIP2025 | **59.59** / **63.74** | <ins>62.00</ins> / <ins>66.66</ins> | 53.40 / 73.61 | <ins>55.64</ins> / <ins>61.66</ins> | 27.56 | 22.20 |
| UniSOT-L | TPAMI2026 | 56.40 / 57.50 | 59.60 / 63.90 | 63.50 / 83.20 | – | – | – |
| SVLTrack-L384 | CVPR2026 | 43.90 / 44.20 | 53.90 / 53.90 | **66.70** / **89.30** | – | – | – |
| MVLM | CVPR2026 | 57.80 / 60.90 | 60.70 / 65.50 | 60.70 / 84.30 | 51.93 / 57.41 | <ins>72.57</ins> | 46.19 |
| Elysium | ECCV2024 | 39.52 / 35.70 | 42.04 / 38.58 | 50.34 / 66.40 | 43.64 / 39.68 | 3.12 | 1.73 |
| LocateAnything | ECCV2026 | 51.12 / 51.66 | 55.68 / 56.09 | 56.72 / 76.25 | 53.68 / 59.60 | 2.91 | 2.12 |
| SAM3.1 | ICLR2026 | 27.36 / 27.79 | 42.13 / 42.31 | 43.07 / 58.52 | 40.43 / 45.39 | 14.21 | 7.06 |
| Qwen3.5 | Alibaba | 45.12 / 41.98 | 52.03 / 53.13 | 51.50 / 74.79 | – | 0.57 | 0.40 |
| R1-Track | arXiv 2025 | 42.58 / 39.84 | 51.23 / 51.22 | 57.84 / 78.80 | 40.78 / 42.51 | 2.58 | 1.92 |
| **CatchAnything** | This work | <ins>58.80</ins> / <ins>63.19</ins> | **63.71** / **68.46** | <ins>65.87</ins> / <ins>87.17</ins> | **56.74** / **67.50** | **147.32** | **97.37** |

### Table 2 · Zero-shot tracking

| Method | Source | LaSOT-ext | WebUOT | WebUAV |
| :--- | :--- | ---: | ---: | ---: |
| UVLTrack-L | AAAI2024 | 32.37 / 32.97 | 33.79 / 28.30 | 17.65 / 20.32 |
| SAVLT-B | TIP2025 | 34.89 / 36.59 | 37.91 / 32.56 | 17.44 / 18.08 |
| SAVLT-L | TIP2025 | 37.12 / 38.37 | 42.33 / 39.77 | 21.66 / 23.79 |
| MVLM | CVPR2026 | 32.73 / 33.36 | 37.43 / 30.59 | 16.00 / 17.05 |
| JointNLT | CVPR2023 | 35.19 / 36.20 | 34.41 / 26.53 | 17.27 / 19.01 |
| Elysium | ECCV2024 | 25.39 / 22.58 | 32.30 / 22.60 | 16.49 / 18.79 |
| LocateAnything | ECCV2026 | <ins>39.79</ins> / <ins>46.74</ins> | **46.15** / <ins>44.25</ins> | <ins>31.82</ins> / <ins>39.16</ins> |
| SAM3.1 | ICLR2026 | 30.68 / 31.29 | 32.91 / 31.89 | 14.88 / 20.23 |
| R1-Track | arXiv 2025 | 34.40 / 36.54 | 35.43 / 28.69 | 26.38 / 32.29 |
| **CatchAnything** | This work | **43.73** / **47.38** | <ins>46.09</ins> / **44.83** | **37.32** / **46.90** |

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
