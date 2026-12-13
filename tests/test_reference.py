"""Regression signatures recorded from the evaluated tracking coordinators."""

import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from inference.run import scoring_options
from inference.profiles import options, PROFILES
from tests import runtime_fixture as fixture


def normalize(value):
    # Policy names are presentation metadata. Frame IDs and decisions are retained.
    if isinstance(value, dict):
        return {
            k: normalize(v)
            for k, v in value.items()
            if k not in ("policy_revision", "version")
        }
    if isinstance(value, list):
        return [normalize(v) for v in value]
    return value


class ReferenceChecks(unittest.TestCase):
    def test_reference_trajectories(self):
        cases = json.loads(
            Path(__file__).with_name("reference_traces.json").read_text()
        )
        self.assertEqual(len(cases), 12)
        for case in cases:
            with (
                self.subTest(**case),
                patch.object(fixture, "PROFILE", case["profile"]),
            ):
                run = fixture.RuntimeContracts().run_arm(
                    None,
                    count=180,
                    score=case["score"],
                    delay=8,
                    invalid_initial=case["invalid"],
                )
                summary_keys = (
                    "initialization_frame",
                    "startup_sampling_offsets",
                    "confirmation_source_frame",
                    "confirmation_frame",
                    "submissions",
                    "resets",
                    "processed_frames",
                )
                event_keys = (
                    "frame",
                    "bbox",
                    "confidence",
                    "reset",
                    "reason",
                    "bank_after",
                )
                trace = dict(
                    profile=case["profile"],
                    score=case["score"],
                    invalid=case["invalid"],
                    boxes=run.boxes.tolist(),
                    requests=run.slow.requests,
                    summary={k: run.summary.get(k) for k in summary_keys},
                    events=[
                        normalize({k: event.get(k) for k in event_keys})
                        for event in run.events
                    ],
                )
                encoded = json.dumps(trace, sort_keys=True).encode()
                self.assertEqual(hashlib.sha256(encoded).hexdigest(), case["sha256"])

    def test_public_profiles_share_weights(self):
        manifests = []
        for name, profile in PROFILES.items():
            args = options(name)
            manifest = json.loads(Path(args["release_manifest"]).read_text())
            self.assertEqual(
                profile["memory_visual_cache"], manifest["memory_visual_cache"]
            )
            manifests.append(manifest["assets"] + manifest["shared"])
        self.assertEqual(len(manifests), 2)
        self.assertEqual(manifests[0], manifests[1])

    def test_protocol_compatibility(self):
        self.assertEqual(scoring_options("mgit"), ("auto",))
        self.assertEqual(scoring_options("frames"), ("auto",))
        for dataset in ("webuot", "webuav"):
            self.assertIn(dataset + "-official", scoring_options(dataset))
            self.assertNotIn(dataset + "-official", scoring_options("lasot"))
        self.assertNotIn("mvlm-default", scoring_options("webuav"))
        self.assertIn("strict-nl", scoring_options("tnl2k"))

    def test_split_files(self):
        from inference.evaluation.adapters_webuot import _sequence_names

        self.assertEqual(len(_sequence_names()), 480)
        splits = Path(__file__).resolve().parents[1] / "inference/evaluation/splits"
        for name, count in {
            "lasot": 280,
            "lasot_ext": 150,
            "tnllt": 50,
            "webuav": 780,
            "mgit": 30,
        }.items():
            with self.subTest(dataset=name):
                path = splits / (name + "_test.json")
                names = (
                    json.loads(path.read_text())
                    if path.exists()
                    else path.with_suffix(".txt").read_text().splitlines()
                )
                self.assertEqual(len(names), count)
                self.assertEqual(len(set(names)), count)
