import itertools
import unittest
from . import hybrid01 as h


class Hybrid(unittest.TestCase):
    def test_whole_crops(self):
        self.assertEqual(h.choose(["ক খ"], ["ক"], ["খ"]), (1, ["ক"]))
        self.assertEqual(h.choose(["ক খ ৩"], ["ক", "ভুল"], ["খ", "খ ৩"]), (2, ["ক", "খ ৩"]))
        self.assertEqual(h.choose(["ক ৩"], ["ক ৪"], ["ক ৩"]), (1, ["ক ৩"]))

    def test_ceiling(self):
        ref = ["ক খ ক গ ৭"]
        a = ["ক ক", "খ", "গ"]
        b = ["খ", "ক", "৭"]
        limit, picked = h.choose(ref, a, b)
        for choice in itertools.product(*zip(a, b)):
            self.assertLessEqual(h.rt.page(ref, choice)["words_read"], limit)
        self.assertTrue(all(c in pair for c, pair in zip(picked, zip(a,b))))

    def test_bad_order(self):
        for actual in (["x"], ["x","x"], ["y","x"]):
            with self.assertRaises(ValueError):
                h.order(["x","y"], actual)

    def test_repeated_tokens_and_alignment_conflict(self):
        # One crop can supply only one of the two conflicting numbers.
        self.assertEqual(h.choose(["১ ২"], ["১"], ["২"]), (0, ["১"]))
        # A later match must not reuse the earlier reference occurrence.
        self.assertEqual(h.choose(["ক খ"], ["খ", "ক"], ["খ", "ক"])[0], 1)
        with self.assertRaises(ValueError):
            h.choose(["ক"], ["ক"], [])

    def test_missing_or_changed_archive_stops(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as folder:
            ledger = Path(folder) / next(iter(h.PINS))
            ledger.parent.mkdir(parents=True)
            ledger.write_text("[]")
            with self.assertRaisesRegex(ValueError, "pin mismatch"):
                h.archive(Path(folder))
