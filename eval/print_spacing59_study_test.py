"""Fail closed on timing, hardware and panel binding mistakes, without a GPU."""
import math
from pathlib import Path
from unittest import TestCase, mock

if __package__:
    from . import print_spacing59_study as study
else:
    import print_spacing59_study as study


class Receipts(TestCase):
    seal = {"gpu": "test", "sources": {}}
    stamp = "2026-12-17T17:57:05.725349+00:00"

    def runtime(self, after=0, **updates):
        report = dict(seed=1217, lock=study.PIN, gpu="test", scripts={}, gaps=study.lock.GAPS,
                      torch="2.8.0+cu128", cuda="12.8", benchmark=False, tf32=False, conv_tf32=True,
                      timestamp=self.stamp, peak_allocated_mib=2.0, peak_reserved_mib=3.0,
                      receipts=dict.fromkeys(study.lock.METHODS), batch_seconds=[.25]*168)
        return study.runtime({**report, **updates}, self.seal, 1217, after)

    def test_order_and_clock(self):
        begin = study.utc(self.stamp)
        self.assertEqual(self.runtime(begin-1), begin+42)
        for change in (dict(after=begin), dict(timestamp=self.stamp[:-6]),
                       dict(timestamp=self.stamp[:-6]+"+06:00"), dict(timestamp=False)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.runtime(**change)

    def test_incomplete_or_invalid_samples(self):
        for times in ([.25]*167, [.25]*169, (.25,)*168, [.25]*167+[True],
                      [.25]*167+[math.inf], [.25]*167+[0.0], [.25]*167+[math.nan]):
            with self.assertRaises(ValueError):
                self.runtime(batch_seconds=times)
        for change in (dict(peak_reserved_mib=math.inf), dict(peak_allocated_mib=True),
                       dict(peak_allocated_mib=3.1), dict(peak_reserved_mib="3"),
                       dict(benchmark=0), dict(gpu="other"), dict(extra=1), dict(receipts={}),
                       dict(seed=1218), dict(lock=""), dict(scripts={"extra": 1})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.runtime(**change)

    def test_named_digests_and_default_size(self):
        paths, pins = {}, {}
        with mock.patch.object(study, "verify", return_value=(paths, pins, {}, {})), \
             mock.patch.object(study.measures, "score", autospec=True, return_value={}) as score:
            study.score(Path("test"))
            score.assert_called_once_with(Path("test/spacing59-dev"), study.measures.PACK, paths, pins=pins)
