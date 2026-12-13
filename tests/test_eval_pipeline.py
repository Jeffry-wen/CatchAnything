"""Failure accounting and scoring isolation in the multi-dataset runner."""

import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from inference.common import atomic_json
from inference.evaluation.data import prediction_path
from inference.evaluation.report import evaluate, export_mgit
from inference.benchmark import parser


class PipelineContracts(unittest.TestCase):
    def fixture(self, folder, *, failed=False, dataset="tnl2k", visibility=None):
        root = Path(folder)
        gt = root / "gt.txt"
        gt.write_text("0,0,10,10\n0,0,10,10\n")
        e = dict(
            name="sample",
            images=["unused0", "unused1"],
            language="target",
            groundtruth=str(gt),
            gt_start=0,
        )
        if dataset == "mgit":
            from PIL import Image

            image = root / "image.jpg"
            Image.new("RGB", (20, 20)).save(image)
            e["images"] = [str(image), str(image)]
        if visibility is not None:
            mask = root / "mask.txt"
            mask.write_text(visibility)
            e["absent"] = str(mask)
        atomic_json(
            root / "dataset_manifest.json",
            dict(
                dataset=dataset,
                split="val" if dataset == "mgit" else "test",
                entries=[e],
                max_frames=0,
                full_benchmark=False,
            ),
        )
        row = dict(
            sequence="sample",
            processed_frames=2,
            initialization_frame=None if failed else 0,
            initial_seconds=1,
            stream_seconds=0 if failed else 1,
            stream_processed_frames=0 if failed else 1,
            eof_drain_seconds=0,
            dropped_frames=0,
        )
        atomic_json(root / "results.json", [row])
        prediction = prediction_path(root, "sample")
        prediction.parent.mkdir(parents=True)
        # Even an apparently correct saved box must fail if initialization failed.
        prediction.write_text("0,0,10,10\n0,0,10,10\n")
        return root

    def test_initialization_failure_remains_in_metrics(self):
        with tempfile.TemporaryDirectory() as folder:
            report = evaluate(
                self.fixture(folder, failed=True), scoring_protocol="strict-nl"
            )
            self.assertEqual(
                report["metrics"], dict(auc=0, precision20=0, norm_precision20=0)
            )
            self.assertEqual(report["initialization_failures"], 1)
            self.assertEqual(report["including_initialization_and_eof_fps"], 2)

    def test_default_score_overrides_only_copy_of_real_first_prediction(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self.fixture(folder)
            path = prediction_path(root, "sample")
            path.write_text("100,100,10,10\n0,0,10,10\n")
            raw, truth = path.read_bytes(), (root / "gt.txt").read_bytes()
            report = evaluate(root)
            self.assertEqual(report["protocol"], "mvlm-default-4186c8f-v1")
            self.assertTrue(report["scoring_first_frame_gt_override"])
            self.assertFalse(report["gt_used_for_initialization"])
            self.assertFalse(report["gt_used_for_resets"])
            self.assertFalse(report["raw_prediction_files_modified"])
            self.assertEqual(report["metrics"]["precision20"], 1)
            audit = report["per_sequence"][0]["first_frame_audit"]
            self.assertEqual(audit["raw_prediction"], [100, 100, 10, 10])
            self.assertEqual(audit["original_gt"], [0, 0, 10, 10])
            self.assertEqual(len(audit["prediction_sha256"]), 64)
            self.assertEqual(path.read_bytes(), raw)
            self.assertEqual((root / "gt.txt").read_bytes(), truth)

    def test_default_reports_startup_failure_without_changing_public_scoring(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self.fixture(folder, failed=True)
            prediction_path(root, "sample").write_text("0,0,0,0\n0,0,0,0\n")
            report = evaluate(root)
            self.assertEqual(report["initialization_failures"], 1)
            self.assertEqual(report["scored_sequences"], 1)
            # Public scoring credits first GT row; later zero-box center is near
            # this GT, so P@20 passes. Failure diagnostics must remain explicit.
            self.assertEqual(report["metrics"]["precision20"], 1)
            self.assertAlmostEqual(report["metrics"]["auc"], 10 / 21, places=6)
            self.assertEqual(
                report["per_sequence"][0]["first_frame_audit"]["raw_prediction"],
                [0, 0, 0, 0],
            )

    def test_worker_rejects_annotation_input_before_loading_models(self):
        from types import SimpleNamespace
        from inference.benchmark import worker

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "worker.json"
            path.write_text(
                json.dumps(
                    [
                        dict(
                            name="sample",
                            images=["frame"],
                            language="target",
                            groundtruth="must-not-reach-model.txt",
                        )
                    ]
                )
            )
            with self.assertRaisesRegex(ValueError, "inference-only worker manifest"):
                worker(SimpleNamespace(worker_manifest=path))

    def test_no_counter_fields_in_metric_means(self):
        with tempfile.TemporaryDirectory() as folder:
            report = evaluate(self.fixture(folder))
            self.assertEqual(
                set(report["metrics"]), {"auc", "precision20", "norm_precision20"}
            )
            self.assertEqual(report["per_sequence"][0]["metrics"]["num_frames"], 2)

    def test_empty_mgit_visibility_is_not_a_scored_benchmark(self):
        with tempfile.TemporaryDirectory() as folder:
            report = evaluate(self.fixture(folder, dataset="mgit", visibility="1,1"))
            self.assertEqual(report["score_status"], "incomplete_scores")
            self.assertEqual(report["scored_sequences"], 0)
            self.assertIsNone(report["metrics"])

    def test_partial_mgit_export_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self.fixture(folder, dataset="mgit")
            with self.assertRaisesRegex(ValueError, "all 30"):
                export_mgit(root)

    def test_dataset_entry_uses_paper_profile_without_gt_flags(self):
        a = parser("lasot").parse_args(
            [
                "--profile",
                "single_gpu",
                "--dataset-root",
                "/data/LaSOT",
                "--output",
                "/tmp/run",
            ]
        )
        self.assertEqual(a.variant, "catchanything")
        self.assertEqual(a.dataset, "lasot")
        self.assertIsNone(a.manifest)
        self.assertEqual(a.scoring_protocol, "auto")

    def test_mgit_server_archive_has_only_result_and_time_roots(self):
        import zipfile
        from inference.evaluation import report as reporting

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            names = json.loads(
                (Path(reporting.__file__).parent / "splits/mgit_test.json").read_text()
            )
            entries = [dict(name=n, images=["0", "1"]) for n in names]
            atomic_json(
                root / "dataset_manifest.json",
                dict(
                    dataset="mgit",
                    split="test",
                    full_benchmark=True,
                    language="first-action-static",
                    entries=entries,
                ),
            )
            atomic_json(root / "results.json", [dict(sequence=n) for n in names])
            for name in names:
                path = prediction_path(root, name)
                path.parent.mkdir(parents=True)
                path.write_text("1,2,3,4\n1,2,3,4\n")
                path.with_suffix(".time.txt").write_text("0.1\n0.2\n")
            exported = export_mgit(root, "model")
            self.assertEqual(exported.name, "model_mgit_tiny_ope_action_test.zip")
            sidecar = json.loads(exported.with_suffix(".submission.json").read_text())
            self.assertEqual(sidecar["language_protocol"], "first-action-static")
            self.assertEqual(sidecar["granularity"], "action")
            self.assertFalse(sidecar["gt_used_for_initialization"])
            self.assertFalse(sidecar["language_updates"])
            with zipfile.ZipFile(exported) as archive:
                self.assertEqual(len(archive.namelist()), 60)
                self.assertIn("result/model_001.txt", archive.namelist())
                self.assertIn("time/model_001.txt", archive.namelist())
