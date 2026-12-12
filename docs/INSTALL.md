# Installation and artifacts

## Native Python environment

Use Linux and Python 3.10. Run `bash scripts/install.sh` in a fresh conda environment. It installs PyTorch 2.7.1 / torchvision 0.22.1 from the official CUDA 12.8 wheels and pins the Local Tracker source. Python dependencies reflect the measured environment (`transformers==4.57.1`, `numpy==1.26.4`, etc.). The [official PyTorch wheel matrix](https://pytorch.org/get-started/previous-versions/) documents the CUDA wheel installation.

For accelerated mode add `pip install -r inference/requirements-tensorrt.txt` (TensorRT 10.9.0.34 and ONNX 1.17.0). Do not install TensorRT for native single-GPU inference. A CUDA toolkit / compiler compatible with this stack may be required for compilation. `torch.compile` adds a substantial first-run warm-up; it is excluded from measured inference FPS.

## Environment image

The planned environment image URL is `https://huggingface.co/<organization>/CatchAnything-Environment` (**placeholder, not yet downloadable**). Once both repositories have pinned revisions and the image hash is available, run these commands from the checkout with Git, Apptainer and `huggingface-hub` installed on the host.

```bash
bash scripts/setup_tracker.sh
python scripts/download_assets.py --artifact environment
python scripts/download_assets.py --artifact weights
mkdir -p .runtime/cache
apptainer exec --nv --no-home \
  --bind "$PWD:$PWD" --bind "$PWD/.runtime/cache:/cache" \
  environment/catchanything.sif /opt/venv/bin/python -m inference.run \
  --profile single_gpu --dataset frames --dataset-root data/demo \
  --gpus 0 --output outputs/demo_container
```

Bind external datasets/weights explicitly if stored outside the checkout. The container image must not carry a private home directory or credentials. Until it is published, use the native installation recipe above.

## Weight layout

```text
weights/
  local_tracker.bin
  semantic_grounder/
    release.json
    inference_config.json
    training_recipe.json
    model.safetensors
    base/                 # processor, tokenizer, config, base tensor shards
    ...license files...
  torch/hub/checkpoints/dinov2_vitl14_pretrain.pth
  engines/                # locally built, accelerated mode only
    local_tracker/lorat.engine
    local_tracker/report.json
    semantic_grounder/prefill.engine
    semantic_grounder/prefill.contract.json
    semantic_grounder/prefill.trt.json
third_party/LoRAT/         # pinned by scripts/install.sh
```

The planned weight URL is `https://huggingface.co/<organization>/CatchAnything` (**placeholder**). `python scripts/download_assets.py --artifact weights` refuses placeholders and verifies every released file after downloading. `python scripts/verify_assets.py --root weights` verifies an existing copy without CUDA or a dataset. The auxiliary DINOv2 file is required by the loader even though the deployed Local Tracker checkpoint contains merged trained weights.

For alternative storage set `FAST_CHECKPOINT`, `SLOW_CHECKPOINT`, `CATCHANYTHING_TORCH_HOME`, `LORAT_ROOT`, and optionally `FAST_ENGINE`, `SLOW_ENGINE` before launching. The default directory is relative to the checkout. An inherited `TORCH_HOME` does not override the bundled DINOv2 file. The checkpoint keys and bundled processor code must remain unchanged to preserve tensor compatibility and hashes.

`python scripts/package_assets.py --help` is the maintainer's packaging tool; it accepts explicit paths, copies only pinned files, and validates the destination. Engines are GPU/TensorRT dependent and should normally be rebuilt locally.
