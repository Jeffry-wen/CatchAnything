"""Read and validate a completed public inference run for engine export."""

import json
from pathlib import Path
from inference.benchmark import parser
from inference.evaluate import resolve_defaults
from inference.assets import configure
from inference.evaluation.data import prediction_path, read_boxes


def load_reference(root):
    root = Path(root).resolve()
    config = json.loads((root / "arguments.json").read_text())
    args = parser().parse_args(
        [
            "--profile",
            config["profile"],
            "--dataset",
            config["dataset"],
            "--output",
            str(root),
        ]
    )
    actions = {a.dest: a for a in parser()._actions}
    for key, value in config.items():
        if key in actions and value is not None:
            setattr(args, key, Path(value) if actions[key].type is Path else value)
    args.preset = "graph"
    args.fast_compile = False
    resolve_defaults(args)
    identity = configure(args, verify_engines=False, validate_dataset=False)
    entries = json.loads((root / "dataset_manifest.json").read_text())["entries"]
    rows = json.loads((root / "results.json").read_text())
    row = next((r for r in rows if r.get("initialization_frame") == 0), None)
    if row is None:
        raise ValueError(
            "Reference needs a sequence with a valid first-frame prediction"
        )
    entry = next(e for e in entries if e["name"] == row["sequence"])
    paths = [Path(p) for p in entry["images"]]
    boxes = read_boxes(prediction_path(root, row["sequence"]))
    return args, identity, entry, paths, boxes
