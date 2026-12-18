"""No training runtime or datasets required."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import development
import prepare
import score


class ScoreTests(unittest.TestCase):
    def test_bn_sources_must_be_consistent(self):
        old, new = prepare.SFT_PAIRS
        with patch.object(prepare, "digest", side_effect=[*old, *new, old[0], new[1]]):
            self.assertEqual(prepare.inventory_size(Path(".")), 689)
            self.assertEqual(prepare.inventory_size(Path(".")), 681)
            with self.assertRaisesRegex(ValueError, "manifest pair"):
                prepare.inventory_size(Path("."))

    def test_reference_drift_is_fatal_before_loading_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest.jsonl").write_text('{"ref":"changed"}\n')
            with self.assertRaisesRegex(ValueError, "reference labels"):
                score.score(root, root)
            with self.assertRaisesRegex(ValueError, "development manifest"):
                list(development.evaluate(root, [root]))

    def test_invented_text_and_blank_are_separate(self):
        made_up = score.measure("১২", "অন্য")
        self.assertEqual((made_up["low_overlap"], made_up["empty"]), (1, 0))
        blank = score.measure("১২", "")
        self.assertEqual((blank["low_overlap"], blank["empty"]), (0, 1))
        self.assertEqual(blank["g_err"], 2)
        self.assertEqual(score.measure("১২", "12")["g_err"], 2)

    def test_wording_slices_retain_caps_and_balance_writers(self):
        rows = [dict(ref="১২  ৩", hyp="১২ ৩", writer="w1", truncated=False),
                dict(ref="৭", hyp="", writer="w2", truncated=False),
                dict(ref="৪", hyp="৫", writer="w2", truncated=True)]
        counts = development.handwriting(rows, {"১২ ৩"})
        self.assertEqual(counts["wording"]["shared"]["exact"], 1)
        self.assertEqual(counts["wording"]["other"]["g_err"], 2)
        self.assertEqual(counts["wording"]["other"]["cap_g_err"], 1)
        self.assertEqual(counts["macro_writer_ger"], 50.0)
        self.assertEqual(counts["lines"], 3)
        self.assertEqual(counts["ger"], 33.333)
        self.assertNotIn("wording", development.handwriting(rows, None))
        with patch.object(development, "digest", return_value="x"):
            with self.assertRaisesRegex(ValueError, "training references"):
                development.shared_references(Path("."), rows)

    def test_bootstrap_is_paired(self):
        ref = [("A", score.measure("১২", "১২"))]
        self.assertEqual(score.paired_interval(ref, [("A", score.measure("১২", "১৩"))]), [50, 50])
        empty = [("A", score.measure("", ""))]
        with self.assertRaisesRegex(ValueError, "empty references"):
            score.paired_interval(empty, empty)
        with self.assertRaises(ValueError):
            score.paired_interval(ref, [("B", score.measure("১২", "১২"))])


if __name__ == "__main__":
    unittest.main()
