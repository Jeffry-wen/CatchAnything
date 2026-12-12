"""One-time LoRA merging and Linear casts for frozen inference weights."""

import torch


def merge_llm_lora_for_inference(model):
    """Merge loaded Qwen adapters once, before weight casts, graphs or serving.

    Accumulate each adapter update in FP32, then restore original parameter
    dtypes. Preserve norms/embeddings and fix the decoder routing after PEFT
    removal. Checkpoint files are never rewritten.
    """
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("LoRA merging requires frozen inference weights")
    if not model.use_llm_lora:
        return 0
    from peft.tuners.lora.layer import LoraLayer

    language_model = model.language_model
    original_dtypes = {id(p): p.dtype for p in language_model.parameters()}
    layers = [m for m in language_model.modules() if isinstance(m, LoraLayer)]
    if not layers:
        raise ValueError("LoRA routing is enabled but no adapters were found")
    for layer in layers:
        layer.float()
    model.language_model = language_model.merge_and_unload(safe_merge=True)
    for parameter in model.language_model.parameters():
        if id(parameter) not in original_dtypes:
            raise RuntimeError(
                "PEFT merge replaced a parameter; cannot restore its precision"
            )
        parameter.data = parameter.data.to(dtype=original_dtypes[id(parameter)])
    model.use_llm_lora = 0
    model.config.use_llm_lora = 0
    return len(layers)


def precast_linear_weights(model, dtype):
    if model.training or any(
        parameter.requires_grad for parameter in model.parameters()
    ):
        raise ValueError("Weight precasting requires a frozen model in eval mode")
    count = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            module.to(dtype=dtype)
            count += 1
    return count
