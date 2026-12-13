"""Export raw predictions/times to the authors' MMOT result layout; no GT overwrite."""

import argparse, json, shutil
from pathlib import Path
from .data import prediction_path, read_boxes


def export(output, tracker="CatchAnything"):
    out = Path(output)
    meta = json.loads((out / "dataset_manifest.json").read_text())
    if (
        meta["dataset"] != "webuav"
        or not meta["full_benchmark"]
        or len(meta["entries"]) != 780
    ):
        raise ValueError("Require complete WebUAV test780")
    if not tracker.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Invalid tracker name")
    dest = out / "official_results/Baseline_Results/WebUAV-3M" / tracker
    (dest / "times").mkdir(parents=True, exist_ok=True)
    for e in meta["entries"]:
        p = prediction_path(out, e["name"])
        t = p.with_suffix(".time.txt")
        if len(read_boxes(p)) != len(e["images"]) or len(
            t.read_text().splitlines()
        ) != len(e["images"]):
            raise ValueError("Incomplete sequence " + e["name"])
        shutil.copy2(p, dest / (e["name"] + ".txt"))
        shutil.copy2(t, dest / "times" / (e["name"] + "_time.txt"))
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--tracker", default="CatchAnything")
    a = p.parse_args()
    print(export(a.output, a.tracker))
