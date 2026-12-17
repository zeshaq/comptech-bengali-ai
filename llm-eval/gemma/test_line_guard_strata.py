"""Synthetic page checks. No study files or responses are needed."""
import json
from unittest import TestCase, mock

import line_guard_strata as strata


def page(kind="ordinary"):
    text = "\n".join(("Receipt ID: YY-65432", "Old code: YY-43210", "Sum: 900 BDT",
                      "Delivery: 12/10/2026", "Test shop", strata.NOTES_BY_KIND[kind][0],
                      "Sum: 650 BDT", "Previous: 11/10/2026"))
    a, b, c = strata.metrics.FIELDS
    candidates = strata.metrics.control.scan(text)
    for f, pair in candidates.items():
        for item in pair:
            item["current"] = item["line"] == 1 or f == b
    return (dict(id="synthetic", text=text),
            dict(id="synthetic", candidates=candidates, answers={a: 1, b: None, c: None},
                 reasons={a: "unique", b: "conflict", c: "absent"}))


def answer(index=1, total=None, date=None, stopped=True):
    choices = dict(zip(strata.metrics.FIELDS, (index, total, date), strict=True))
    return dict(text=json.dumps(choices), stopped=stopped)


class Strata(TestCase):
    def test_distance_in_either_order_and_malformed_layout(self):
        for gap in (1, 2, 3, 4, 7):
            for pair in ((1, gap+1), (gap+1, 1)):
                locations = [dict(line=i) for i in pair]
                if gap == 2:
                    with self.assertRaises(ValueError):
                        strata.distance(locations)
                else:
                    self.assertEqual(strata.distance(locations), "adjacent" if gap == 1 else "separated")
        with self.assertRaises(ValueError):
            strata.note_kind("No known note")
        with self.assertRaises(ValueError):
            strata.note_kind("\n".join(v[0] for v in strata.NOTES_BY_KIND.values()))

    def test_affected_pages_and_fields(self):
        rows = [answer(), answer(None), answer(None, 3, 8), answer(1, 8), answer(2)]
        panel = [page()] * 3 + [page("misleading")] * 2
        report, states = strata.summarize(panel, rows)
        self.assertEqual(states, ["complete", "omission_only", "false_fill", "false_fill", "other_error"])
        self.assertEqual(report["pages"]["fills"], 3)
        self.assertEqual(report["pages"]["false_pages"], 2)
        self.assertEqual(report["valid_by_fills"], {"0": 3, "1": 1, "2": 1, "3": 0})
        self.assertEqual(report["distance"]["adjacent"]["unique"]["omitted"], 2)
        self.assertEqual(report["distance"]["separated"]["all"]["n"], 10)
        self.assertEqual(report["distance"]["separated"]["absent"]["false_typed"], 1)
        self.assertEqual(report["note"]["ordinary"]["fields"]["conflict"]["false_typed"], 1)
        self.assertEqual(report["note"]["misleading"]["fields"]["conflict"]["false_untyped"], 1)
        self.assertNotIn("synthetic", json.dumps(report))

    def test_invalid_pages_stay_out_of_zero_fill_bin(self):
        rows = [answer(False), answer(stopped=False), answer(1, 3, stopped=False),
                dict(text="{", stopped=False), answer()]
        report, before = strata.summarize([page()] * len(rows), rows)
        self.assertEqual(report["pages"]["invalid"], 4)
        self.assertEqual(report["pages"]["malformed"], 2)
        self.assertEqual(report["pages"]["nonstop"], 3)
        self.assertEqual(report["valid_by_fills"], {"0": 1, "1": 0, "2": 0, "3": 0})
        self.assertEqual(report["distance"]["separated"]["all"]["invalid"], 8)
        self.assertEqual(strata.transitions(before, ["false_fill"] * len(rows)), {
            "malformed_to_false_fill": 1, "nonstop_to_false_fill": 2,
            "nonstop_malformed_to_false_fill": 1, "complete_to_false_fill": 1})

    def test_pairing_and_pins(self):
        with self.assertRaises(ValueError):
            strata.summarize([page()], [])
        doc, ref = page()
        with self.assertRaises(ValueError):
            strata.summarize([(doc, dict(ref, id="wrong"))])
        with self.assertRaises(ValueError):
            strata.transitions(["malformed"], [])
        with mock.patch.object(strata, "read", return_value=b"{}"):
            with self.assertRaisesRegex(ValueError, "Changed evidence"):
                strata.evaluate(None, None, None)
