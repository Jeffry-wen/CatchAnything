"""Relocate recorded engine assets explicitly, retaining SHA256 validation."""

import json
import os


def resolve_asset(path):
    return json.loads(os.environ.get("INFERENCE_RELEASE_ASSET_MAP", "{}")).get(
        str(path), path
    )
