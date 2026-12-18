"""Invented CPU-only checks for the internal training diagnostic."""
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from . import line_pilot as lp
else:
    import line_pilot as lp


class TestMeasures(unittest.TestCase):
    def test_unchanged_normalization_and_alignment(self):
        examples = [('ক " খ', "ক খ"), ("দৃশ্য ক্রম", "দৃশ্য কাজ"), ("পথ ।", "পথ৷"), ("ক্ষ", "")]
        counts = Counter()
        for ref, raw in examples:
            counts.update(lp.measure(ref, raw, ref))
        expected = lp.hw_score.score([dict(ref=r, hyp=h) for r, h in examples])
        result = lp.summary(counts, counts, Counter())["logical"]
        for rate in ("cer", "wer", "ger"):
            self.assertEqual(result["percent"][rate], expected[rate.upper() + "_%"])
        self.assertEqual(result["percent"]["conjunct_recall"], expected["conjunct_recall_all_%"])
        self.assertEqual(result["conj_ref"], sum(expected["conjunct_n"].values()))
        self.assertEqual((result["literal"], result["exact"], result["empty_on_nonempty"]), (0, 2, 1))

    def test_composition_and_unseen_character(self):
        row = lp.measure("কো", "ক\u09c7\u09be", "ক\u09c7\u09be")
        self.assertEqual((row["literal"], row["nfc"], row["exact"]), (0, 1, 1))
        self.assertEqual((row["unseen_cp"], row["unseen_cp_ok"], row["unseen_wrong"]), (1, 1, 0))
        missing = lp.measure("কো", "ক", "ক")
        self.assertEqual((missing["unseen_lines"], missing["unseen_wrong"], missing["unseen_cp_ok"]), (1, 1, 0))

    def test_digit_order_script_absence_and_empty(self):
        ref = "০২"
        a, b = (lp.measure(ref, h, ref) for h in ("02", "২"))
        self.assertEqual((a["digits_ok"], a["script_only"], a["value_ok"]), (0, 1, 1))
        self.assertEqual((b["digits_ok"], b["script_only"], b["value_ok"]), (0, 0, 0))
        self.assertEqual(lp.measure("২৩", "৩২", "২৩")["value_ok"], 0)
        self.assertEqual(lp.measure("ক", "<x3>ক", "ক")["invented_digits"], 1)
        self.assertEqual(lp.measure("", "৭", "৭")["nonempty_on_empty"], 1)
        self.assertEqual(lp.measure("ক", "“”", "ক")["empty_output"], 1)

    def test_weighted_draws_and_undefined_rates(self):
        folders = [(Counter(g_ref=g, g_err=x, digit_refs=i==0), Counter(g_err=y), Counter())
                   for i, (g, x, y) in enumerate([(1, 0, 1), (11, 4, 1), (5, 3, 2), (9, 3, 6)])]
        stats = lp.intervals(folders)
        values = []
        for draw in product(folders, repeat=4):
            values.append(100*sum(b["g_err"]-a["g_err"] for a, b, _ in draw)/sum(a["g_ref"] for a, _, _ in draw))
        bounds = [sorted(values)[math.ceil(len(values)*q)-1] for q in (.025, .975)]
        self.assertEqual(stats["metrics"]["ger"]["paired_95_pp"], bounds)
        self.assertEqual(stats["metrics"]["digit_value"]["undefined_draws"], 3**4)
        self.assertIsNone(stats["metrics"]["conjunct_recall"]["paired_95_pp"])
        self.assertEqual(sum(n for _, n in lp.draws(8)), 8**8)


class TestStreams(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.refs = lp.References("১২ক", (
            lp.Line(512, 0, 1, True, "১১"), lp.Line(512, 1, 0, False, "১২"),
            lp.Line(768, 0, 0, True, "ক"), lp.Line(1024, 0, 1, False, "খ")))
        self.items = [dict(bucket=l.bucket, slot=l.slot, ids=ids)
                      for l, ids in zip(self.refs.lines, ([1,1], [1,2], [3], []), strict=True)]

    def write(self, name, items):
        path = self.root / name
        path.write_text("".join(json.dumps(row)+"\n" for row in items), encoding="utf-8")
        return path

    def test_strict_is_nested_and_empty_stays_in_denominator(self):
        before = self.write("logical", self.items)
        self.items[0]["ids"] = [1]
        self.items[-1]["ids"] = [2]
        after = self.write("reordered", self.items)
        result = lp.compare(self.refs, before, after)
        a, s = result["all"], result["strict"]
        self.assertEqual((a["logical"]["n"], a["logical"]["exact"], a["logical"]["empty_ids"]), (4, 3, 1))
        self.assertEqual((s["logical"]["n"], s["logical"]["exact"], s["logical"]["digit_refs"]), (2, 2, 1))
        self.assertEqual(s["paired"]["delta_pp"]["ger"], 100/3)
        self.assertEqual(s["paired"]["exact_lost"], 1)
        self.assertEqual(a["paired"]["invented_digits_gained"], 1)
        self.assertEqual(a["reordered"]["unseen_lines"], 1)
        self.assertEqual([f["logical"]["g_ref"] for f in s["folders"]], [1, 2])
        self.assertEqual(s["bootstrap"]["metrics"]["ger"]["paired_95_pp"], [0, 50])
        serialized = json.dumps(result, ensure_ascii=False, allow_nan=False)
        self.assertNotIn("১১", serialized)
        self.assertNotIn('"slot"', serialized)

    def test_reject_changed_shape_and_non_ids(self):
        def reject(items):
            with self.assertRaises(ValueError):
                lp.predictions(self.refs, self.write("bad", items))
        reject(self.items[::-1])
        reject(self.items[:-1])
        reject(self.items + self.items[-1:])
        reject([self.items[1], *self.items[1:]])
        for bad in (dict(slot=False), dict(bucket=512.), dict(text=""), dict(ids=None), dict(ids=[False]),
                    dict(ids=[1.]), dict(ids=[0]), dict(ids=["2"]), dict(ids=[4]), dict(ids=[1]*129)):
            reject([dict(self.items[0], **bad), *self.items[1:]])
        path = self.write("duplicate", self.items)
        path.write_text(path.read_text().replace('"ids":', '"ids": [], "ids":', 1))
        with self.assertRaises(ValueError):
            lp.predictions(self.refs, path)

    def test_reference_pin(self):
        (self.root / "lines47").mkdir()
        (self.root / "lines47/summary.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            lp.reference(self.root)
