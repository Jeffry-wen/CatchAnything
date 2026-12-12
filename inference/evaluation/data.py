"""Annotation validation and frozen catalogs; used outside the model worker."""

import json
from pathlib import Path
import re
import numpy as np
from inference.common import sha256

DATASETS = (
    "tnl2k",
    "lasot",
    "lasot-ext",
    "otb99-lang",
    "mgit",
    "tnllt",
    "webuot",
    "webuav",
    "frames",
)


def load_catalog(dataset, root, split, mgit_language="first-action"):
    if dataset == "frames":
        from .frames import load_frames

        return load_frames(root)
    from .adapters_tnl_otb import load_tnl2k, load_otb99_lang
    from .adapters_lasot import load_lasot, load_lasot_ext
    from .adapters_mgit import load_mgit
    from .adapters_tnllt import load_tnllt
    from .adapters_webuot import load_webuot
    from .adapters_webuav import load_webuav

    loader = dict(
        zip(
            DATASETS,
            (
                load_tnl2k,
                load_lasot,
                load_lasot_ext,
                load_otb99_lang,
                load_mgit,
                load_tnllt,
                load_webuot,
                load_webuav,
            ),
        )
    )[dataset]
    options = dict(language_mode=mgit_language) if dataset == "mgit" else {}
    entries = loader(Path(root).expanduser().resolve(), split=split, **options)
    if not entries or len({e["name"] for e in entries}) != len(entries):
        raise ValueError("Empty or duplicate sequence catalog")
    return entries


def read_boxes(path):
    rows = []
    for number, line in enumerate(
        Path(path).read_text(encoding="utf-8-sig").splitlines(), 1
    ):
        if not line.strip():
            continue
        fields = re.split(r"[,\s]+", line.strip())
        if len(fields) != 4:
            raise ValueError(f"Expected four XYWH fields: {path}:{number}")
        try:
            rows.append([float(v) for v in fields])
        except ValueError as error:
            raise ValueError(f"Invalid numeric row: {path}:{number}") from error
    if not rows:
        raise ValueError(f"Empty boxes: {path}")
    return np.asarray(rows, dtype=np.float64)


def annotations(entry):
    """Only preparation/scoring uses this function; never called by model workers."""
    if entry.get("groundtruth") is None:
        return None, None
    gt = read_boxes(entry["groundtruth"])
    start = entry.get("gt_start", 0)
    count = entry.get("gt_count")
    gt = gt[start : None if count is None else start + count]
    if len(gt) != len(entry["images"]):
        raise ValueError(
            f"Frame/GT mismatch: {entry['name']}: {len(entry['images'])}/{len(gt)}"
        )
    visible = np.ones(len(gt), dtype=bool)
    if entry.get("target_visible"):
        values = np.atleast_1d(np.loadtxt(entry["target_visible"])).reshape(-1)
        if len(values) != len(gt) or not np.isin(values, [0, 1]).all():
            raise ValueError("Invalid target visibility: " + entry["name"])
        visible &= values == 1
    for field in ("full_occlusion", "out_of_view", "absent", "shotcut"):
        if not entry.get(field):
            continue
        raw = Path(entry[field]).read_text(encoding="utf-8-sig").strip()
        values = np.asarray([float(v) for v in re.split(r"[,\s]+", raw) if v])
        if len(values) != len(gt) or not np.isin(values, [0, 1]).all():
            raise ValueError(f"Invalid visibility vector: {entry['name']}/{field}")
        visible &= values == 0
    return gt, visible


def validate(entries):
    for entry in entries:
        if not entry["language"].strip() or len(entry["images"]) < 2:
            raise ValueError("Missing language or too few frames: " + entry["name"])
        annotations(entry)
        entry["annotation_sha256"] = {
            field: sha256(Path(entry[field]))
            for field in (
                "groundtruth",
                "full_occlusion",
                "out_of_view",
                "absent",
                "shotcut",
                "language_source",
                "target_visible",
                "decoded_frames_manifest",
            )
            if entry.get(field)
        }
    return entries


def verify_annotations(entry):
    for field, digest in entry.get("annotation_sha256", {}).items():
        if sha256(Path(entry[field])) != digest:
            raise ValueError("Annotations changed since preparation: " + entry[field])


def prediction_path(output, name):
    from inference.common import sequence_key

    return (
        Path(output)
        / "sequences"
        / sequence_key(name)
        / (name.replace("/", "_") + ".boxes.txt")
    )
