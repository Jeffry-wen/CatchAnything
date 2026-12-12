"""Export current slow checkpoint's real MTP prefill and live attention mask."""

import argparse
import json
import os
from pathlib import Path
import torch
from PIL import Image
from safetensors.torch import save_file
from inference.models.slow_backend.runtime import SlowPlusRuntime
from inference.models.slow_backend.qwen_prefill import QwenPrefill
from inference.common import sha256
from inference.core.slow_fast_sys.io_utils import _image_paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference-run", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    from inference.tools.reference import load_reference

    args, identity, entry, paths, boxes = load_reference(a.reference_run)
    checkpoint = args.slow_checkpoint
    reference_run = identity
    slow = SlowPlusRuntime(
        config_path=checkpoint / "inference_config.json",
        checkpoint_path=checkpoint,
        device="cuda:0",
        precision="bfloat16",
        max_new_tokens=64,
        use_continuous_fallback=False,
        decoding_mode="mtp_continuous_iou03",
        vision_attention_backend="sdpa",
    )
    decoder = slow.model._decoder()
    original = decoder.forward
    captured = {}

    def capture(*args, **kwargs):
        if not captured and kwargs.get("past_key_values") is None:
            captured.update(
                x=kwargs["inputs_embeds"],
                positions=kwargs["position_ids"],
                mask=decoder._create_attention_mask(
                    inputs_embeds=kwargs["inputs_embeds"], past_key_values_length=0
                ),
            )
        return original(*args, **kwargs)

    decoder.forward = capture
    path = paths[0]
    try:
        slow.localize(
            current_image=Image.open(path).convert("RGB"),
            current_frame=0,
            language=entry["language"],
            memory_slots=[None] * 6,
        )
    finally:
        decoder.forward = original
    x, positions, mask = captured["x"], captured["positions"], captured["mask"]
    wrapper = QwenPrefill(decoder).eval()
    names = ["hidden"] + [
        f"{kind}_{i}" for i in range(len(decoder.layers)) for kind in ("key", "value")
    ]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode(), slow._autocast():
        reference = wrapper(x, positions, mask)
        torch.onnx.export(
            wrapper,
            (x, positions, mask),
            str(a.output),
            input_names=["embeddings", "positions", "mask"],
            output_names=names,
            opset_version=17,
            dynamo=False,
            do_constant_folding=True,
            dynamic_axes={
                "embeddings": {1: "sequence"},
                "positions": {1: "sequence"},
                "mask": {2: "sequence", 3: "sequence"},
                **{n: {(1 if n == "hidden" else 2): "sequence"} for n in names},
            },
        )
    sample = dict(
        embeddings=x.contiguous(),
        positions=positions.contiguous(),
        mask=mask.contiguous(),
    )
    sample.update({n: v.contiguous() for n, v in zip(names, reference)})
    save_file(sample, str(a.output.with_suffix(".safetensors")))
    contract = dict(
        checkpoint=str(checkpoint),
        checkpoint_identity_sha256=sha256(checkpoint / "release.json"),
        merged_lora_layers=slow.merged_layers,
        merge_order="checkpoint_fp32_lora_then_bf16_precast",
        dynamic_sequence=True,
        num_layers=len(decoder.layers),
        shape=list(x.shape),
        asset_sha256={
            f: h
            for f, h in reference_run["verified_assets"].items()
            if Path(f).is_relative_to(checkpoint)
        },
    )
    a.output.with_suffix(".contract.json").write_text(
        json.dumps(contract, indent=2) + "\n"
    )
    print(json.dumps(contract), flush=True)


if __name__ == "__main__":
    main()
