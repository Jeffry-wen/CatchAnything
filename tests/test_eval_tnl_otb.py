"""Dataset contract tests; no model, GPU, or downloaded data is required."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from inference.evaluation import adapters_tnl_otb as adapters


class TestNLAdapters(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, relative, text="fixture"):
        p = self.root / relative
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return p

    def test_tnl_flat_layout_preserves_original_names_and_language(self):
        self._write("test/example/imgs/10.jpg")
        self._write("test/example/imgs/2.jpg")
        self._write("test/example/imgs/.ignore")
        self._write(
            "test/example/groundtruth.txt", "GT IS NOT PARSED BY THE INFERENCE ADAPTER"
        )
        self._write("test/example/language.txt", "the red car, on the left\n")
        self._write("test/example/language_rebuttal_simple.txt", "do not select this")
        with patch.object(adapters, "_tnl_test_names", return_value=["subset/example"]):
            (entry,) = adapters.load_tnl2k(self.root)
        self.assertEqual(entry["name"], "subset/example")
        self.assertEqual([Path(x).name for x in entry["images"]], ["2.jpg", "10.jpg"])
        self.assertEqual(entry["language"], "the red car, on the left")
        self.assertIsNone(entry["gt_count"])

    def test_tnl_missing_language_and_ambiguous_copies_fail(self):
        self._write("example/imgs/1.jpg")
        self._write("example/groundtruth.txt")
        with patch.object(adapters, "_tnl_test_names", return_value=["subset/example"]):
            with self.assertRaises(FileNotFoundError):
                adapters.load_tnl2k(self.root)
            self._write("example/language.txt", "target")
            self._write("test/example/imgs/1.jpg")
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                adapters.load_tnl2k(self.root)

    def test_otb_frame_offset_is_not_gt_offset(self):
        spec = dict(
            name="BlurCar1",
            path="BlurCar1/img",
            startFrame=247,
            endFrame=248,
            nz=4,
            ext="jpg",
            anno_path="BlurCar1/groundtruth_rect.txt",
        )
        self._write("OTB_videos/BlurCar1/img/0247.jpg")
        self._write("OTB_videos/BlurCar1/img/0248.jpg")
        self._write("OTB_videos/BlurCar1/groundtruth_rect.txt", "1,2,3,4\n2,3,4,5\n")
        self._write("OTB_query_test/BlurCar1.txt", "the car, closest to us")
        with patch.object(adapters, "_otb_test_spec", return_value=[spec]):
            (entry,) = adapters.load_otb99_lang(self.root)
            self.assertEqual(entry["gt_start"], 0)
            self.assertEqual(entry["gt_count"], 2)
            self.assertEqual(Path(entry["images"][0]).name, "0247.jpg")
            (self.root / "OTB_videos/BlurCar1/img/0248.jpg").unlink()
            with self.assertRaises(FileNotFoundError):
                adapters.load_otb99_lang(self.root)

    def test_original_human4_language_alias_keeps_second_target(self):
        spec = dict(
            name="Human4_2",
            path="Human4/img",
            startFrame=1,
            endFrame=2,
            nz=4,
            ext="jpg",
            anno_path="Human4/groundtruth_rect.2.txt",
        )
        for frame in ("0001", "0002"):
            self._write(f"OTB_videos/Human4/img/{frame}.jpg")
        self._write("OTB_videos/Human4/groundtruth_rect.2.txt", "1,2,3,4\n2,3,4,5\n")
        self._write("OTB_query_test/Human4.txt", "man in blue\n")
        with patch.object(adapters, "_otb_test_spec", return_value=[spec]):
            (entry,) = adapters.load_otb99_lang(self.root)
            self.assertEqual(entry["name"], "Human4_2")
            self.assertEqual(entry["language"], "man in blue")
            self.assertTrue(
                str(entry["groundtruth"]).endswith("groundtruth_rect.2.txt")
            )
            self.assertTrue(entry["language_source"].endswith("Human4.txt"))

    def test_frozen_splits_and_special_target_ids(self):
        self.assertEqual(len(adapters._tnl_test_names()), 700)
        seqs = adapters._otb_test_spec()
        self.assertEqual(len(seqs), 48)
        self.assertEqual(
            sum(
                s["endFrame"] - s["startFrame"] + 1 - s.get("initOmit", 0) for s in seqs
            ),
            29077,
        )
        by_name = {s["name"]: s for s in seqs}
        self.assertNotIn("David", by_name)
        self.assertEqual(
            by_name["Human4_2"]["anno_path"], "Human4/groundtruth_rect.2.txt"
        )
        self.assertEqual(by_name["Board"]["nz"], 5)
        for load in (adapters.load_tnl2k, adapters.load_otb99_lang):
            with self.assertRaises(ValueError):
                load(self.root, split="train")


if __name__ == "__main__":
    unittest.main()
