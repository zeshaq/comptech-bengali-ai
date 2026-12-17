from datetime import datetime, timezone
import unittest

import schema66_receipts as receipts


class CostAndShape(unittest.TestCase):
    def setUp(self):
        self.meta = dict(index=4, order=0, model=receipts.run.source.MODELS["haiku"],
                         seal=receipts.PIN, request="0"*64)
        self.usage = dict(cache_creation_input_tokens=0, cache_read_input_tokens=0, input_tokens=1200, output_tokens=32)
        self.prev = datetime(2026,1,1,tzinfo=timezone.utc)
        self.row = dict(self.meta, usage=self.usage, reported_usage=dict(self.usage,inference_geo="not_available"),
                        text="{}", parts=1, seconds=1.1, cost_micro=1360, stop="end_turn", rate_delays=[],
                        timestamp="2026-12-17T19:10:00+00:00")

    def test_geo(self):
        self.assertEqual(receipts.validate(self.row,self.meta,"haiku",self.prev)[1],1360)
        with self.assertRaises(ValueError):
            receipts.usage(self.row["reported_usage"],"sonnet")
        for bad in ("us", "other"):
            with self.assertRaises(ValueError):
                receipts.usage(dict(self.usage, inference_geo=bad),"haiku")

    def test_reject_changes(self):
        for d in (dict(order=1), dict(parts=0), dict(seconds=0), dict(cost_micro=1361),
                  dict(reported_usage=dict(self.usage, input_tokens=1199)),
                  dict(usage=dict(self.usage, cache_read_input_tokens=False)), dict(rate_delays=[1])):
            with self.assertRaises(ValueError):
                receipts.validate({**self.row,**d},self.meta,"haiku",self.prev)
