"""Small synthetic partitions with known extra cuts, mergers and ambiguous evidence."""
from collections import Counter, defaultdict
import unittest

import numpy as np

if __package__:
    from . import print_tracking_ordinary as d
else:
    import print_tracking_ordinary as d


def word(text, l, r):
    return dict(text=text, box=[l, 1, r, 9])


class GapDiagnostics(unittest.TestCase):
    def setUp(self):
        image = np.full((10, 36), 240, np.uint8)
        for l, r in [(1, 5), (8, 10), (15, 21), (23, 27)]:
            image[1:9, l:r] = 20
        self.line = d.m.ink.Line.observe(image)
        self.gold = [word("A", 1, 10), word("A", 15, 27)]
        self.boxes = [w["box"] for w in self.gold]

    def test_interior_and_true_gap(self):
        spaces, inside, boxes = d.partition_geometry(self.line, self.gold)
        self.assertEqual(spaces, {(10, 15): 0})
        self.assertEqual(inside, {(5, 8): 0, (21, 23): 1})
        self.assertEqual(boxes, self.boxes)
        cuts = {"compact": {(5, 8)}, "expanded": {(10, 15), (21, 23)}}
        shift = d.changes(spaces, cuts)
        self.assertEqual((shift["fixed_miss"], shift["new_false"], shift["fixed_false"]), (1, 1, 1))
        geometry = {k: defaultdict(Counter) for k in cuts}
        ratios = {k: defaultdict(lambda: defaultdict(list)) for k in cuts}
        ref = dict(words=self.gold, face="test", paper="test", size=18, kind="en")
        d.gap_stats(self.line, ref, spaces, inside, cuts, geometry, ratios)
        self.assertEqual(geometry["compact"]["en"]["both"], 1)
        self.assertEqual(geometry["expanded"]["en"]["extra_latin"], 1)
        self.assertEqual(geometry["expanded"]["en"]["extra_sole"], 1)
        self.assertEqual(geometry["expanded"]["en"]["extra_word_2"], 1)
        self.assertEqual(geometry["expanded"]["en"]["extra_compound"], 1)
        self.assertEqual(geometry["compact"]["en"]["extra_heading"], 1)
        self.assertEqual(ratios["expanded"]["en/false"]["over_height"], [2/8])
        self.assertEqual(ratios["compact"]["en/miss"]["over_median_gap"], [5/3])

    def test_unreachable_geometry_fails(self):
        # One masked run cannot account for two separate reference words.
        self.assertRaises(ValueError, d.partition_geometry, self.line,
                          [word("A", 1, 2), word("B", 3, 10), self.gold[1]])

    def test_misses_vs_reading(self):
        ok, c = d.readout(self.gold, [self.gold[0], word("", 15, 27)], self.boxes)
        self.assertFalse(ok)
        self.assertEqual((c["intact_wrong"], c["cuts_ok_fail"], c["missed"]), (1, 1, 0))
        segmented = [word("A", 1, 5), word("A", 8, 10), self.gold[1]]
        ok, c = d.readout(self.gold, segmented, self.boxes)
        self.assertFalse(ok)
        self.assertEqual((c["extras"], c["cuts_wrong_fail"], c["missed"]), (2, 1, 1))
        self.assertTrue(d.readout([], [])[0])
        self.assertFalse(d.readout([], [word("", 1, 5)])[0])

    def test_same_text_other_box_has_no_credit(self):
        a, b = self.gold
        first = [a, word("A", 15, 21)]
        second = [word("A", 1, 5), b]
        self.assertEqual(d.evidence(self.gold, self.boxes, [first])[0], "unknown")
        self.assertEqual(d.evidence(self.gold, self.boxes, [first, second])[:2], ("correct", False))
        self.assertEqual(d.evidence(self.gold, self.boxes, [self.gold])[:2], ("correct", True))
        bad = [word("B", 1, 10), b]
        state, _, c = d.evidence(self.gold, self.boxes, [bad, self.gold])
        self.assertEqual((state, c["conflict"]), ("unknown", 1))
        # One observed wrong word rules the page out even with another unseen word.
        self.assertEqual(d.evidence(self.gold, self.boxes, [bad[:1]])[0], "wrong")

    def test_exact_nfc_script_and_decimal(self):
        gold = [word("\u0995\u09cb", 1, 10)]
        emitted = [word("\u0995\u09c7\u09be", 1, 10)]
        self.assertEqual(d.evidence(gold, self.boxes[:1], [emitted, gold])[0], "correct")
        self.assertEqual(d.tag([]), "no_regions")
        self.assertEqual(d.tag([{"text": ""}, {"text": "0a"}]), "no_decimal")
        self.assertEqual(d.tag([{"text": ""}, {"text": "০1"}]), "some_decimal")
        self.assertEqual(d.tag([{"text": "০1"}, {"text": "1"}]), "all_decimal")
        self.assertFalse(d.readout([word("০", 1, 10)], [word("0", 1, 10)])[0])

    def test_page_bound(self):
        ok = dict(bn=True, en=False, mixed=True, target=True, negative=True)
        observed = {k: ("correct", True) for k in d.ORDINARY}
        bad = dict(bn=False, en=True, mixed=False)
        counts = d.page_counts(ok, observed, bad)
        self.assertEqual((counts["failed_correct"], counts["failed_correct_whole_partitions_seen"]), (1, 1))
        observed["en"] = ("correct", False)
        self.assertEqual(d.page_counts(ok, observed, bad)["failed_correct_whole_partitions_seen"], 0)
        observed["en"] = ("unknown", False)
        self.assertEqual(d.page_counts(ok, observed, bad)["failed_unknown"], 1)
        self.assertEqual(d.page_counts(dict(ok, en=True), observed, bad)["passing_unknown"], 1)
        for k in ("target", "negative"):
            counts = d.page_counts(dict(ok, **{k: False}), observed, bad)
            self.assertEqual((counts["fixed_fail"], counts["failed_unknown"]), (1, 0))


if __name__ == "__main__":
    unittest.main()
