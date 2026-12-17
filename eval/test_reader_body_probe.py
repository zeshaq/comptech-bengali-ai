"""No sibling repositories, service or tokens needed for these probes."""
import json
from types import SimpleNamespace
import unittest

import reader_body_probe as probe


class BodyProbe(unittest.TestCase):
    def setUp(self):
        self.meta = dict(call_id="1" * 32, correlation_id="2" * 32, line_index=0)
        self.raw = json.dumps(dict(model="scripted-ocr", metadata=self.meta, messages=[])).encode()
        self.candidate = probe.substitute(self.raw)
        self.cap = 128
        self.reserved = (len(self.candidate) + 1) // 2 + self.cap

    def prepared(self, *, call="3" * 32, cost=None, **extra):
        data = dict(model=probe.STUB.model, messages=[], max_tokens=self.cap, **extra)
        fields = dict(self.meta, gateway_call_id=call, expected_model_revision=probe.STUB.revision,
                      reserved_tokens=self.reserved if cost is None else cost)
        return SimpleNamespace(body=json.dumps(data).encode(), data=data,
                               attempt=SimpleNamespace(gateway_call_id=call, fields=lambda: fields))

    def test_changes_only_the_scripted_model_and_preserves_spacing(self):
        self.assertEqual(len(self.candidate), len(self.raw) + 45)
        self.assertEqual(json.loads(self.candidate), dict(json.loads(self.raw), model=probe.STUB.model))
        for wrong in [self.candidate, self.raw.replace(b": ", b":")]:
            with self.assertRaises(AssertionError):
                probe.substitute(wrong)

    def test_preserves_three_distinct_ids_and_rejects_reuse(self):
        seen = set()
        for call in (self.meta["call_id"], self.meta["correlation_id"], "short"):
            with self.assertRaisesRegex(AssertionError, "trace"):
                probe.validate_attempt(self.candidate, self.prepared(call=call), self.cap, seen)
        self.assertEqual(probe.validate_attempt(self.candidate, self.prepared(), self.cap, seen), self.reserved)
        with self.assertRaisesRegex(AssertionError, "trace"):
            probe.validate_attempt(self.candidate, self.prepared(), self.cap, seen)

    def test_forwarded_metadata_budget_and_revision_drift(self):
        with self.assertRaisesRegex(AssertionError, "forwarded"):
            probe.validate_attempt(self.candidate, self.prepared(metadata=self.meta), self.cap, set())
        with self.assertRaisesRegex(AssertionError, "reservation"):
            probe.validate_attempt(self.candidate, self.prepared(cost=self.reserved - 1), self.cap, set())
        prepared = self.prepared()
        fields = prepared.attempt.fields()
        fields["expected_model_revision"] = "b" * 40
        with self.assertRaisesRegex(AssertionError, "revision"):
            probe.validate_attempt(self.candidate, prepared, self.cap, set())
