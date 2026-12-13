"""Translate serialized configuration fields without altering any tensor names.

Numeric namespaces in the base configuration describe its on-disk schema.
The runtime uses descriptive names for attention and fusion operators.
"""

import json
import re

_FIELD_GROUPS = {
    4: "cross",
    5: "residual",
    6: "readout",
    7: "temporal",
    9: "region",
    10: "patch",
}
_MIXERS = {
    2: "temporal",
    3: "current_attention",
    4: "token_fusion",
    5: "residual_fusion",
    6: "direct_readout",
    7: "confidence_biased_temporal",
    9: "dynamic_gate",
    10: "patch_fusion",
    14: "extended_readout",
}


def mixer_name(value):
    if value in _MIXERS.values():
        return value
    match = re.fullmatch(r"(?:temporal|current_to_memory)_v(\d+)", value)
    if not match or int(match[1]) not in _MIXERS:
        raise ValueError(f"Unknown serialized memory mixer: {value}")
    return _MIXERS[int(match[1])]


def model_configuration(base_path):
    source = json.loads((base_path / "config.json").read_text())
    config = {}
    for name, value in source.items():
        field = re.fullmatch(r"memory_v(\d+)_(.+)", name)
        if field:
            name = f"memory_{_FIELD_GROUPS[int(field[1])]}_{field[2]}"
        if name == "memory_mixer_version":
            value = mixer_name(value)
        if name in config:
            raise ValueError(f"Ambiguous checkpoint field: {name}")
        config[name] = value
    return config
