import unittest
from unittest.mock import patch
from tests import runtime_fixture as fixture
from inference.profiles import PROFILES
from inference.system.takeover import takeover_decision


class Cooperation(unittest.TestCase):
    def test_both_profiles_complete_without_gt(self):
        for profile in PROFILES:
            for score in [0.2, 0.6, 0.95]:
                with (
                    self.subTest(profile=profile, score=score),
                    patch.object(fixture, "PROFILE", profile),
                ):
                    run = fixture.RuntimeContracts().run_arm(
                        None, count=180, delay=8, score=score, invalid_initial=True
                    )
                    self.assertEqual(len(run.boxes), 180)
                    self.assertEqual(run.summary["initialization_frame"], 1)
                    self.assertIsNone(run.slow.pending)
                    self.assertGreater(run.summary["submissions"], 0)
                    if score >= PROFILES[profile]["instant_threshold"]:
                        ordinary = [e for e in run.events if e.get("candidate")]
                        self.assertTrue(all(not e["reset"] for e in ordinary))

    def test_mean_never_authorizes_takeover(self):
        decision = dict(
            end_frame=60, ready=True, window_frames=50, mean_confidence=0.01
        )
        self.assertFalse(
            takeover_decision(decision, 0.95, 60, threshold=0.6)["allowed"]
        )
