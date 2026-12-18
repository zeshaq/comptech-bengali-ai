from collections import Counter
from copy import deepcopy
from decimal import Decimal
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from . import pilot_score as scorer, pilot_cases
else:
    import pilot_score as scorer, pilot_cases


class Ledger(unittest.TestCase):
    def setUp(self):
        self.cases = pilot_cases.cases()
        self.refs = [g for g, _, _ in self.cases]
        self.preds = [p for _, p, _ in self.cases if p is not None]

    def test_existing_independent_ledger(self):
        for ref, p, expected in self.cases:
            with self.subTest(ref["id"]):
                result = scorer.page(ref, p)
                if expected is not None:
                    self.assertEqual({k: result["counts"][k] for k in expected}, expected)
        full = scorer.score(self.refs, self.preds, draws=100)
        self.assertEqual(full, scorer.score(self.refs[::-1], self.preds[::-1], draws=100))
        groups = full["groups"]
        counts = groups["printed"]["counts"]
        self.assertEqual([counts[k] for k in pilot_cases._COLUMNS], [62, 63, 54, 41, 53, 34, 9, 4, 17])
        self.assertEqual(groups["blank"]["counts"]["clean_blank"], 1)
        self.assertEqual(groups["unsupported"]["counts"]["withheld_unsupported"], 1)
        self.assertEqual(full["silent_pages_including_controls"], 18)
        self.assertFalse(any(full["proposed_counts_only"].values()))
        self.assertEqual(full["printed_intervals"]["documents"], 32)
        self.assertEqual(full["printed_percent"]["word_recall"], 3400/62)

    def test_review_and_unmarked_missing(self):
        ref, example, _ = next(x for x in self.cases if x[0]["id"] == "iou-edge")
        extra = deepcopy(example)
        extra["page_state"] = "failure"
        marked = scorer.page(ref, extra)
        self.assertEqual(marked["counts"]["automatic_correct"], 0)
        self.assertEqual(marked["counts"]["exact_pages"], 0)
        self.assertEqual(marked["counts"]["raw_correct"], 1)
        for rows in ([], [dict(example, lines=[])]):
            d = scorer.score([ref], rows, draws=24)
            self.assertEqual(d["groups"]["printed"]["numeric"]["silent_fields"], 1)
            self.assertEqual(d["printed_percent"]["word_recall"], 0.)
            self.assertIsNone(d["printed_percent"]["word_precision"])
            self.assertEqual(d["printed_intervals"]["intervals"]["word_precision"]["undefined"], 24)
        result = scorer.score([ref], [extra], draws=24)
        self.assertEqual(result["silent_pages_including_controls"], 0)

    def test_line_membership_changes(self):
        a = pilot_cases._line("A", "B")
        b = pilot_cases._line("C", y=56)
        ref = dict(self.refs[0], lines=[a, b])
        left, right = deepcopy([a, b])
        right["words"].insert(0, left["words"].pop())
        right["words"][0]["before"] = ""
        right["words"][1]["before"] = " "
        p = dict(self.preds[0], lines=[left, right])
        result = scorer.page(ref, p)["counts"]
        self.assertEqual((result["matched"], result["raw_correct"], result["matched_lines"]), (3,3,2))
        self.assertEqual(result["exact_pages"], 0)

    def test_limits_on_integers(self):
        data = Counter(pages=500, words=10000, automatic_correct=9900, exact_pages=475)
        self.assertTrue(all(scorer.goals(data, 0).values()))
        self.assertFalse(scorer.goals(data, 1)["no_silent_numeric_pages"])
        for k in ("pages", "automatic_correct", "exact_pages"):
            copy = data.copy()
            copy[k] -= 1
            self.assertFalse(all(scorer.goals(copy, 0).values()))
        result = scorer.score(self.refs[-4:], self.preds[-4:])
        self.assertIsNone(result["printed_intervals"])
        self.assertTrue(all(v is None for v in result["printed_percent"].values()))

    def test_cluster_uneven(self):
        # Two pages in one document must travel together, including the missing one.
        a, b, c = self.refs[:3]
        b["document"] = a["document"]
        result = scorer.score([a,b,c], self.preds[:1], draws=256)
        self.assertEqual(result["printed_intervals"]["documents"], 2)
        self.assertEqual(result["printed_intervals"]["intervals"]["word_recall"]["percent_95"], [0,40])
        self.assertEqual(result["printed_intervals"]["intervals"]["page_exact"]["percent_95"], [0,50])
        self.assertGreater(result["printed_intervals"]["intervals"]["word_precision"]["undefined"], 0)

    def test_roster_validation(self):
        a, b = self.refs[:2]
        p = self.preds[0]
        for refs, rows in (([], []), ([a,a], []), ([a],[p,p]), ([b],[p]),
                           ([a], [None]), ([dict(a, kind="blank")], []),
                           ([dict(a, document="")], [p])):
            with self.assertRaises(ValueError):
                scorer.score(refs, rows, draws=2)
        for extra in (dict(lines=[dict(words=[], poly=[])]), dict(output_states=None),
                      dict(id=b["id"]), dict(confidence=1.), dict(page_state="ok"),
                      dict(field_states={0:"review"}), dict(output_states={True:"review"})):
            with self.assertRaises(ValueError):
                scorer.page(a, dict(p, **extra))

    def test_wire_format(self):
        def read(x):
            return list(scorer.records(x, observed=True))
        raw = b"".join((json.dumps(p)+"\n").encode() for p in self.preds)
        self.assertEqual(read(raw), self.preds)
        self.assertEqual(read(raw[:-1]), self.preds)
        self.assertEqual(read(b""), [])
        self.assertEqual(list(scorer.records(b'{"x":0.12}', observed=False)), [{"x": Decimal(".12")}])
        for corrupt in (b'{"x":0,"x":1}', b'{"x":NaN}', b'{"x":Infinity}', raw+b"\n", b"\n", b'\xff',
                        b'{"field_states":{"00":"review"},"output_states":{}}',
                        b'{"field_states":{"0":"review","0":"failure"},"output_states":{}}'):
            with self.assertRaises(ValueError):
                read(corrupt)
        with TemporaryDirectory() as tmp:
            file = Path(tmp)/"page"
            file.write_bytes(raw)
            pin = sha256(raw).hexdigest()
            self.assertEqual(scorer.read(file, pin), raw)
            file.write_bytes(raw+b" ")
            with self.assertRaises(ValueError):
                scorer.read(file, pin)
