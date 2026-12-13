import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from inference.system.takeover import takeover_decision, apply_replay_reset


def window(mean, frame=60, ready=True):
    return dict(end_frame=frame, ready=ready, window_frames=50, mean_confidence=mean)


class ReplayTests(unittest.TestCase):
    def test_or_boundary_and_missing_window(self):
        for mean, instant, expected in [
            (0.74, 0.95, False),
            (0.95, 0.74, True),
            (0.75, 0.75, False),
            (0.95, 0.95, False),
            (0.1, 0.1, True),
        ]:
            self.assertEqual(
                takeover_decision(window(mean), instant, 60)["allowed"], expected
            )
        self.assertFalse(takeover_decision(window(0.1, frame=59), 0.95, 60)["allowed"])
        self.assertFalse(takeover_decision(window(float("nan")), 0.95, 60)["allowed"])
        self.assertTrue(
            takeover_decision(window(None, ready=False), 0.5, 60)["allowed"]
        )
        self.assertFalse(
            takeover_decision(window(None, ready=False), 0.9, 60)["allowed"]
        )

    def run_replay(self, mean, instant, candidate_score=0.2):
        class Candidate:
            def initialize(self, *a):
                self.steps = []

            def track(self, image, info):
                self.steps.append(info["frame_index"])
                return dict(target_bbox=[1, 2, 3, 4], best_score=candidate_score)

        candidate = Candidate()
        original = object()
        fast = NS(tracker=original, create_candidate_tracker=lambda: candidate)
        cache = NS(
            frame_indices=(58, 59, 60),
            capacity=96,
            plan=lambda *a: [59, 60],
            image=lambda f: object(),
        )
        main = NS(bbox_xywh=[1, 2, 3, 4], confidence=instant)
        result = apply_replay_reset(
            fast,
            object(),
            [1, 2, 3, 4],
            object(),
            60,
            main,
            source_frame=58,
            cache=cache,
            max_steps=2,
            mode="D",
            stable=True,
            mean_decision=window(mean),
            prediction_factory=lambda box, confidence, seconds: NS(
                bbox_xywh=box, confidence=confidence
            ),
        )
        return fast, original, candidate, main, result

    def test_replay_before_gate_no_overlap_deferral(self):
        for mean, instant, accept in [
            (0.8, 0.8, False),
            (0.8, 0.7, True),
            (0.7, 0.8, False),
        ]:
            fast, old, cand, main, (pred, accepted, details) = self.run_replay(
                mean, instant
            )
            self.assertEqual(cand.steps, [59, 60])
            self.assertEqual(accepted, accept)
            self.assertIs(fast.tracker, cand if accept else old)
            self.assertFalse(details["deferred"])
            if not accept:
                self.assertIs(pred, main)

    def test_nonfinite_instant_and_exact_boundary(self):
        for confidence in [float("nan"), float("inf"), float("-inf"), 0.75]:
            self.assertFalse(takeover_decision(window(0.1), confidence, 60)["allowed"])
        self.assertTrue(takeover_decision(window(0.95), 0.749999, 60)["allowed"])

    def test_invalid_candidate(self):
        fast, old, cand, main, (pred, accepted, details) = self.run_replay(
            0.1, 0.1, float("nan")
        )
        self.assertFalse(accepted)
        self.assertIs(fast.tracker, old)
        self.assertIsNone(details["takeover_gate"])


if __name__ == "__main__":
    unittest.main()
