"""Official B/L/g-378 geometry without the private UVLTrack environment module."""

import os
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]


def parameters(parameter_name=None):
    variant = os.environ.get("LORAT_VARIANT", "B-378")
    if parameter_name is not None:
        names = {
            "lorat_base_378_tnl2k_bbox": "B-378",
            "lorat_large_378_tnl2k_bbox": "L-378",
            "lorat_giant_378_tnl2k_bbox": "g-378",
        }
        if parameter_name not in names:
            raise ValueError(f"Unknown LoRAT parameter name: {parameter_name}")
        variant = names[parameter_name]
    if variant not in ("B-378", "L-378", "g-378"):
        raise ValueError(f"Unsupported LoRAT variant: {variant}")
    filename = {
        "B-378": "base-378.bin",
        "L-378": "large-378.bin",
        "g-378": "giant-378.bin",
    }[variant]
    root = (
        Path(os.environ.get("LORAT_ROOT", str(ROOT / "third_party/LoRAT")))
        .expanduser()
        .resolve()
    )
    weights = (
        Path(os.environ.get("LORAT_WEIGHT_PATH", str(ROOT / "assets/lorat" / filename)))
        .expanduser()
        .resolve()
    )
    return SimpleNamespace(
        variant=variant,
        lorat_root=str(root),
        weight_path=str(weights),
        allow_cpu=False,
        torch_dtype="float32",
        use_amp=True,
        amp_dtype="float16",
        backbone_name={"B-378": "ViT-B/14", "L-378": "ViT-L/14", "g-378": "ViT-g/14"}[
            variant
        ],
        backbone_drop_path_rate={"B-378": None, "L-378": 0.1, "g-378": 0.4}[variant],
        template_size=(196, 196),
        search_region_size=(378, 378),
        template_feat_size=(14, 14),
        search_region_feat_size=(27, 27),
        response_map_size=(27, 27),
        template_area_factor=2.0,
        search_area_factor=5.0,
        min_object_size=10.0,
        window_penalty=0.45,
        interpolation_mode="bilinear",
        interpolation_align_corners=False,
        normalization="imagenet",
    )


def validate_assets(params):
    if not (Path(params.lorat_root) / "trackit").is_dir():
        raise FileNotFoundError(
            "Set LORAT_ROOT to the pinned official LoRAT checkout: " + params.lorat_root
        )
    if not Path(params.weight_path).is_file():
        raise FileNotFoundError(
            "Set LORAT_WEIGHT_PATH to the matching LoRAT checkpoint: "
            + params.weight_path
        )
