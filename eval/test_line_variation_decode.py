from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import json

if __package__:
    from . import line_variation_decode as decoder
else:
    import line_variation_decode as decoder


class Variation(TestCase):
    def setUp(self):
        self.batches = [dict(width=w, n=min(32,n-i), seconds=.02, copy_seconds=.003)
                        for w,n in decoder.pilot.BUCKETS.items() for i in range(0,n,32)]
        self.info = dict(batches=self.batches, warmup_seconds=.1, prep_seconds=.2, load_seconds=.3,
                         peak_allocated=10, peak_reserved=12, malformed=0)

    def test_batch_accounting(self):
        stats = decoder.batch_times(self.info)
        self.assertAlmostEqual(stats["forward_seconds"], .48)
        self.assertAlmostEqual(stats["copy_seconds"], .072)
        for bad in (0, float("inf"), -1.):
            self.batches[0]["copy_seconds"] = bad
            with self.assertRaises(ValueError):
                decoder.batch_times(self.info)

    def test_padded_tail_rejected(self):
        self.batches[-1]["n"] = 32
        with self.assertRaises(ValueError):
            decoder.batch_times(self.info)

    def test_stored_paths(self):
        rows = [dict(bucket=512,slot=2,raw={"greedy":[1, 1, 3]})]
        raw = decoder.predictions(rows,"greedy")
        self.assertEqual(json.loads(raw),dict(bucket=512,slot=2,ids=[1,1,3]))
        with TemporaryDirectory() as temp:
            p = Path(temp)/"unused"
            self.assertEqual(decoder.save(p,raw), decoder.digest(p))
            with self.assertRaises(FileExistsError):
                decoder.save(p,b"changed")

    def test_fixed_sources(self):
        self.assertTrue(all(decoder.digest(Path(m.__file__)) == pin for m,pin in decoder.SCRIPTS.items()))
        self.assertEqual(set(decoder.NAMES), set(decoder.metrics.METHODS))
        self.assertIs(decoder.beam, decoder.native.ref)
