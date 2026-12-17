"""Synthetic checks for the writer 9 replay. No original images, labels or model needed."""
import tempfile
import unittest
from pathlib import Path

from eval import bn9_diagnostic as trial


class DiagnosticTests(unittest.TestCase):
    def test_floor_edges_and_nominal_two_pixel_box(self):
        line = "1 0.017804 0.315734 0.002967 0.012672"
        left, top, right, bottom = trial.boxes([line], (947, 674, 3))[0]
        self.assertEqual((left, top, right, bottom), (11, 292, 12, 305))
        left, top, right, bottom = trial.boxes([line], (730, 537))[0]
        self.assertEqual((right - left, bottom - top), (2, 10))
        for invalid in ("1 0.5 0.5 0 0.2", "1 0.5 0.1 0.5 0.4"):
            with self.assertRaises(ValueError):
                trial.boxes([invalid], (100, 100))

    def test_retains_last_annotation_and_only_drops_known_sliver(self):
        boxes = [(5, i * 38, 655, 36 + i * 38) for i in range(22)]
        boxes.insert(8, (11, 292, 12, 305))
        actual = trial.ordered(3, boxes)
        self.assertEqual([i for i, _ in actual], [i for i in range(1, 24) if i != 9])
        self.assertEqual(actual[-1], (23, boxes[-1]))
        boxes[8] = (11, 292, 13, 305)
        with self.assertRaisesRegex(ValueError, "sliver"):
            trial.ordered(3, boxes)

    def test_rejects_equal_counts_with_inconsistent_geometry(self):
        boxes = [(5, i * 30, 480, 27 + i * 30) for i in range(22)]
        self.assertEqual(len(trial.ordered(1, boxes)), 22)
        for invalid in ([boxes[0], boxes[0], *boxes[2:]], list(reversed(boxes)),
                        [(5, 0, 480, 130), *boxes[1:]]):
            with self.assertRaisesRegex(ValueError, "order"):
                trial.ordered(1, invalid)
        with self.assertRaisesRegex(ValueError, "number"):
            trial.ordered(1, boxes[1:])

    def test_join_uses_every_reading_and_counts_failures(self):
        refs = [dict(ref="১২"), dict(ref="৩ ।")]
        rows = [dict(hyp="১২ ৩।", truncated=True), dict(hyp="", truncated=False)]
        result = trial.page_score(refs, rows)
        self.assertEqual((result["exact_pages"], result["g_err"]), (1, 0))
        self.assertEqual((result["crops"], result["empty"], result["truncated"]), (2, 1, 1))
        self.assertGreater(trial.page_score(refs, rows * 2)["g_err"], 0)
        empty = trial.page_score(refs, [])
        self.assertEqual((empty["empty_pages"], empty["g_err"]), (1, empty["g_ref"]))

    def test_rejects_missing_assets_and_unpinned_history(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            with self.assertRaisesRegex(ValueError, "source asset"):
                trial.sources(folder)
            (folder / "manifest.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "validation"):
                trial.references(folder)
            (folder / "predictions.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "historical"):
                trial.pair([folder, folder], [], original=True)


if __name__ == "__main__":
    unittest.main()
