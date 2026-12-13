"""Continuous-head readout from AR or MTP's existing prompt prefill.

Does not select boxes or change production defaults. Use within inference_mode
and the same autocast context as generation. The model must not be shared by
concurrent inference threads during the capture.
"""

from contextlib import contextmanager


@contextmanager
def capture_continuous_head(model, track_query_mask):
    mask = track_query_mask.bool()
    if mask.ndim != 2 or not bool((mask.sum(dim=1) == 1).all()):
        raise ValueError("Expected one TRACK_QUERY per prompt")
    length = mask.shape[1]
    captured = {}

    def hook(module, args, output):
        hidden = output.last_hidden_state
        # MTP appends six speculative positions; original prompt positions
        # remain causal and cannot attend those positions. Later cached steps
        # must not overwrite the prompt-only readout.
        if not captured and hidden.shape[1] >= length:
            features = hidden[:, :length][mask].reshape(mask.shape[0], -1)
            captured["boxes_cxcywh"], captured["presence_logits"] = model.bbox_head(
                features
            )

    handle = model._decoder().register_forward_hook(hook)
    try:
        yield captured
    finally:
        handle.remove()
