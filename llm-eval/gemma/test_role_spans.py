"""Invented strings only. These tests exercise error attribution without a model."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import role_spans as spans

K, A, D = spans.role_metrics.FIELDS


def span(line, start, end):
    return dict(line=line, start=start, end=end)


def reference(valid, candidates, answer="অ৯"):
    return dict(id="test", answers={K: answer, A: None, D: None},
                candidates={K: candidates}, evidence={K: valid}, slice="core")


class Attribution(unittest.TestCase):
    def test_unicode_extra_and_substring(self):
        s = span(1, 2, 4)
        ref = reference([s], [s])
        text = "৳【অ৯】\u2003"
        for value, name in (("অ৯", "expected_exact"), ("【অ৯】\u2003", "expected_punctuation_or_space"),
                            ("অ৯】", "expected_punctuation_or_space"), ("৳【অ৯", "expected_other"),
                            ("৯", "no_candidate"), ("অ৯\n", "unlocated")):
            self.assertEqual(spans.classify(text, ref, K, value), (name, False))

    def test_conflict_and_cited_line(self):
        a, b = span(1, 0, 2), span(2, 0, 2)
        ref = reference([], [a, b], None)
        text = "অ৯\nক৮।"
        self.assertEqual(spans.classify(text, ref, K, "ক৮", 2), ("competing_exact", False))
        self.assertEqual(spans.classify(text, ref, K, "ক৮।"), ("competing_punctuation_or_space", False))
        self.assertEqual(spans.classify(text, ref, K, "ক৮", 1), ("unlocated", False))
        self.assertEqual(spans.classify(text, ref, K, "ক৮", 3), ("unlocated", False))

    def test_repetitions_and_ambiguity(self):
        a, b = span(1, 0, 2), span(2, 0, 2)
        text = "অ৯।\nঅ৯।"
        ref = reference([a, b], [a, b])
        self.assertEqual(spans.classify(text, ref, K, "অ৯।"), ("expected_punctuation_or_space", True))
        ref = reference([a], [a, b])
        self.assertEqual(spans.classify(text, ref, K, "অ৯।"), ("ambiguous", True))
        self.assertEqual(spans.classify(text, ref, K, "অ৯।", 2), ("competing_punctuation_or_space", False))
        self.assertEqual(spans.classify("৯৯৯", ref, K, "৯৯"), ("ambiguous", True))
        ref = reference([a], [a, span(1, 3, 5)])
        self.assertEqual(spans.classify("অ৯ ক৮", ref, K, "অ৯ ক৮"), ("multiple_candidates", False))

    def test_exclude_omissions_invalid_stops_and_correct(self):
        def answer(value, stopped=True):
            return dict(stopped=stopped, text=json.dumps({K: value, A: None, D: None}))
        s = span(1, 0, 2)
        ref = reference([s], [s])
        doc = dict(id="test", text="অ৯।")
        rows = [answer("অ৯।"), answer(None), answer("অ৯"), answer("অ৯।", False),
                dict(stopped=True, text="{}"), answer("অ৯")]
        refs = [ref]*5 + [dict(reference([], [s], None), slice="conflict")]
        official = {"all": dict(wrong_value=1, false_fill=1), "slice/core": dict(wrong_value=1)}
        result = spans.summarize([doc]*6, refs, "original", rows, official)
        self.assertEqual(result["all"]["present"]["expected_punctuation_or_space"], 1)
        self.assertEqual(result["all"]["absent"]["competing_exact"], 1)
        self.assertEqual(result["core"]["absent"]["errors"], 0)
        self.assertNotIn("অ৯", json.dumps(result, ensure_ascii=False))
        official["all"]["wrong_value"] = 0
        with self.assertRaisesRegex(ValueError, "mismatch"):
            spans.summarize([doc]*6, refs, "original", rows, official)

    def test_reject_tampering(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "artifact"
            pin = sha256(b"aggregate").hexdigest()
            path.write_bytes(b"aggregate")
            self.assertEqual(spans.pinned(path, pin), b"aggregate")
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed"):
                spans.pinned(path, pin)
