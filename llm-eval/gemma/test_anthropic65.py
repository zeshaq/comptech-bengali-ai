"""Purely local integrity checks using an invented response, without a network client."""
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import anthropic65_study as study


class ExternalText(TestCase):
    def setUp(self):
        self.t = datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.expected = dict(model=study.requests.MODELS["sonnet"], index=2, order=1, request="test", seal="pin")
        usage = dict(input_tokens=1206, output_tokens=30, cache_creation_input_tokens=0, cache_read_input_tokens=0)
        self.row = dict(self.expected, text="{}", stop="end_turn", parts=1, seconds=2.1, usage=usage,
                        timestamp="2026-01-02T00:00:00+00:00", cost_micro=4068, rate_delays=[])

    def test_stream_contains_only_generated_user_text(self):
        with TemporaryDirectory() as t:
            path = Path(t)
            study.requests.prepare(path)
            self.assertEqual(len(list(path.iterdir())), 2)
            pair = []
            for key in study.requests.MODELS:
                file = path/(key+".jsonl")
                records = list(map(json.loads, file.read_bytes().splitlines()))
                self.assertEqual(len(records), 240)
                for r in records:
                    self.assertEqual(r.keys(), {"model","messages","max_tokens","temperature"})
                    self.assertEqual((r["temperature"], r["max_tokens"]), (0, 128))
                    self.assertEqual(len(r["messages"]), 1)
                    m = r["messages"][0]
                    self.assertEqual(m.keys(), {"role","content"})
                    self.assertEqual(m["role"], "user")
                    self.assertEqual(m["content"].count("\n["), 8)
                pair.append([r["messages"] for r in records])
            self.assertEqual(pair[0], pair[1])
            with self.assertRaises(ValueError):
                study.requests.prepare(path)

    def test_stream_drift_fails_before_output(self):
        with TemporaryDirectory() as t, mock.patch.object(study.requests, "PROMPTS", "other"):
            with self.assertRaises(ValueError):
                study.requests.prepare(Path(t))
            self.assertFalse(list(Path(t).iterdir()))

    def test_cost_and_identity(self):
        name, charge, stamp = study.validate(self.row, self.expected, self.t)
        self.assertEqual((name, charge), ("sonnet", 4068))
        self.assertEqual(study.runtime([self.row])["cost_micro"], charge)
        for item in (dict(cost_micro=1), dict(model="other"), dict(index=3), dict(extra=True),
                     dict(stop="error"), dict(parts=True), dict(rate_delays=[0]), dict(seconds=float("nan")),
                     dict(timestamp="2026-01-02"), dict(order=True)):
            with self.assertRaises(ValueError):
                study.validate({**self.row, **item}, self.expected, self.t)
        with self.assertRaises(ValueError):
            study.validate(self.row, self.expected, stamp)

    def test_unplanned_usage(self):
        for changes in (dict(cache_creation_input_tokens=10), dict(input_tokens=True), dict(extra=1),
                        dict(output_tokens=0), dict(input_tokens=4101)):
            bad = dict(self.row, usage={**self.row["usage"], **changes})
            with self.assertRaises(ValueError):
                study.validate(bad, self.expected, self.t)

    def test_stops(self):
        for changes in (dict(parts=2), dict(stop="max_tokens"), dict(stop="refusal")):
            self.assertFalse(study.translate([{**self.row, **changes}])[0]["stopped"])
        self.assertTrue(study.translate([self.row])[0]["stopped"])
