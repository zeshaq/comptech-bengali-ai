from unittest import TestCase
if __package__:
    from . import type63_study as t
else:
    import type63_study as t


class ObserverTiming(TestCase):
    def setUp(self):
        self.block = dict(mode="field", n=25440, input_sha256=t.runs.SPLITS["fields"][2],
                          predictions_sha256="a"*64, seconds=8.0, batch_seconds=[.01]*795, regions=25440,
                          peak_allocated_mib=32., peak_reserved_mib=64., max_frame_regions=500,
                          wide_fields=321, wide_regions=321)

    def test_timing(self):
        data = t.timing(self.block, "fields", "a"*64)
        self.assertEqual((data["batches"], data["p95"]), (795, .01))
        for split, pin in (("probe", "a"*64), ("fields", "b"*64)):
            with self.assertRaises(ValueError):
                t.timing(self.block, split, pin)
        self.block["batch_seconds"].pop()
        with self.assertRaises(ValueError):
            t.timing(self.block, "fields", "a"*64)

    def test_invalid(self):
        for d in (dict(seconds=7.9), dict(peak_reserved_mib=31), dict(batch_seconds=[float("nan")]*795)):
            with self.assertRaises(ValueError):
                t.timing({**self.block, **d}, "fields", "a"*64)

    def test_pairing(self):
        result = t.nested(lambda x:x)
        self.assertEqual(set(result), {"noto", "diverse"})
        self.assertEqual({tag for v in result.values() for tag in v.values()}, set(t.runs.FITS))
