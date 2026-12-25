"""Synthetic aggregate receipts for LAB-02."""
import unittest

from scripts.lab_comparison import compare


def receipt(run="a", **changes):
    data = dict(schema=1, run_id=run, source_snapshot="panel-1", split="dev",
                protocol_revision="p1", scorer_revision="s1",
                state="completed", validation="passed", timestamp="2026-12-26T01:00:00Z",
                measurement="measured", report_id="demo-" + run, issue=35,
                model=dict(revision="reader-" + run, licence="MIT",
                           native_evidence=False, qualification="unqualified"),
                denominators=dict(pages=5, words=100, numbers=10),
                metrics=dict(correct_words=95, omissions=2, extra_words=3,
                             numeric_errors=1, referrals=0, latency_ms=120,
                             cost_usd=0.02))
    data.update(changes)
    return data


class ComparisonTests(unittest.TestCase):
    def test_same_pages_different_numeric_denominator(self):
        other = receipt("b")
        other["denominators"]["numbers"] += 1
        with self.assertRaisesRegex(ValueError, "numbers"):
            compare(receipt(), other)

    def test_matched_readers_keep_regressions_and_provenance(self):
        other = receipt("b")
        other["metrics"].update(correct_words=97, numeric_errors=2, extra_words=105)
        other["model"].update(native_evidence=True, qualification="qualified")
        report = compare(receipt(), other)
        rows = report["metrics"]
        self.assertEqual(rows["correct_words"], dict(baseline=95, candidate=97,
                                                     delta=2, denominator=100))
        self.assertEqual(rows["numeric_errors"]["delta"], 1)
        self.assertEqual(rows["extra_words"]["candidate"], 105)
        self.assertEqual(rows["latency_ms"]["denominator"], 5)
        self.assertEqual(rows["cost_usd"]["delta"], 0)
        self.assertEqual(report["candidate"]["report_id"], "demo-b")
        self.assertEqual(report["candidate"]["issue"], 35)
        self.assertEqual(report["models"]["candidate"], other["model"])
        self.assertEqual(report["models"]["baseline"]["qualification"], "unqualified")

    def test_missing_metrics_on_either_or_both_sides(self):
        report = compare(receipt(metrics={"referrals": 0}),
                         receipt("b", metrics={"cost_usd": 0, "referrals": None}))
        rows = report["metrics"]
        self.assertEqual(rows["referrals"], dict(baseline=0, candidate=None,
                                                 delta=None, denominator=5))
        self.assertIsNone(rows["cost_usd"]["baseline"])
        self.assertEqual(rows["cost_usd"]["candidate"], 0)
        self.assertIsNone(rows["omissions"]["delta"])
        self.assertIsNone(rows["omissions"]["candidate"])

    def test_mismatched_context(self):
        for key, value in dict(split="test", protocol_revision="p2",
                               scorer_revision="s2", source_snapshot="panel-2",
                               measurement="simulated").items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                compare(receipt(), receipt("b", **{key: value}))

    def test_simulation_cannot_confer_qualification(self):
        a = receipt(measurement="simulated")
        b = receipt("b", measurement="simulated")
        b["metrics"]["correct_words"] = 98
        result = compare(a, b)
        self.assertEqual(result["measurement"], "simulated")
        self.assertEqual(result["models"]["candidate"]["qualification"], "unqualified")
        self.assertNotIn("qualification", result["metrics"])

    def test_reject_invalid_receipts_even_when_both_agree(self):
        for key, value in dict(schema=2, run_id="../private", state="failed",
                               validation="pending", timestamp="yesterday",
                               measurement="unknown", split="", records=[],
                               denominators={"pages": 5}, model={}).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(receipt(**{key: value}), receipt("b", **{key: value}))

    def test_reject_invalid_counts_and_fields(self):
        for section, key, value in [
            ("metrics", "omissions", 6), ("metrics", "referrals", 6),
            ("metrics", "extra_words", -1), ("metrics", "numeric_errors", True),
            ("metrics", "latency_ms", float("inf")), ("metrics", "cost_usd", float("nan")),
            ("metrics", "qualification", 1), ("denominators", "pages", 0),
            ("denominators", "words", 100.0), ("model", "native_evidence", 1),
        ]:
            a = receipt()
            a[section][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(a, receipt("b"))

    def test_duplicate_run(self):
        with self.assertRaisesRegex(ValueError, "run_id"):
            compare(receipt(), receipt())

    def test_missing_metrics_do_not_disable_denominator_checks(self):
        for unit in ("pages", "words", "numbers"):
            other = receipt("b", metrics={})
            other["denominators"][unit] += 1
            with self.subTest(unit=unit), self.assertRaisesRegex(ValueError, unit):
                compare(receipt(metrics={}), other)

    def test_invented_numbers_and_silent_subset(self):
        other = receipt("b", metrics=dict(numeric_errors=11, silent_numeric_errors=2))
        rows = compare(receipt(), other)["metrics"]
        self.assertEqual(rows["numeric_errors"]["delta"], 10)
        self.assertIsNone(rows["silent_numeric_errors"]["delta"])
        other["metrics"]["silent_numeric_errors"] = 12
        with self.assertRaisesRegex(ValueError, "Silent"):
            compare(receipt(), other)
