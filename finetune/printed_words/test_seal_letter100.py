"""Invented score receipts only. Check model binding, timing, precision and completeness."""
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import seal_letter100 as seal

data, pool = seal.data, seal.pooled


class Seals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(os.umask, os.umask(0o077))
        seal.local.cpu.isolate()
        seal.local.cpu.configure()

    def test_chronology(self):
        now = datetime.now(timezone.utc)
        meta = dict(timestamp=now.isoformat(), finished=now.isoformat(), max_rss_kib=15)
        seal.chronology(meta, now.timestamp()-1)
        with self.assertRaises(ValueError):
            seal.chronology(meta, now.timestamp())
        with self.assertRaises(ValueError):
            seal.chronology(dict(meta, finished="2026-01-01"), 0)

    def test_pooled_receipt(self):
        stage = "fit"
        n = seal.store.COUNT[stage]
        values = np.linspace(-4., 4., n, dtype="<f8")
        model, train, arrays = "1"*64, "2"*64, "3"*64
        stamp = datetime.now(timezone.utc).isoformat()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, summary = root/"scores.f64", root/"summary.json"
            path.write_bytes(values.tobytes())
            meta = dict(method=pool.METHOD, split=stage, n=n, batch=64, inputs=seal.INPUTS[stage],
                        model=model, train=train, arrays=arrays, timestamp=stamp, finished=stamp,
                        frozen=seal.store.FROZEN, features="e"*64, max_rss_kib=123, process_seconds=2.,
                        seconds=1., linear_seconds=.1, batch_seconds=[.001]*(n//64),
                        environment=pool.settings(), sources=pool.sources(), files={path.name:data.digest(path)})

            def verify(**changes):
                if summary.exists():
                    summary.unlink()
                pin = data.write(summary, dict(meta, **changes))
                return seal.pooled_scores(root, pin, arrays, model, train, stage)

            self.assertEqual(verify(), meta)
            for changes in (dict(model=train), dict(n=n-64), dict(linear_seconds=.99),
                            dict(features="x"), dict(seconds=float(0)), dict(hidden=True),
                            dict(batch_seconds=[.001]*(n//64-1)), dict(inputs=seal.INPUTS["dev"])):
                with self.assertRaises(ValueError):
                    verify(**changes)
            for raw in (values.astype("<f4").tobytes(), (values*np.nan).tobytes()):
                path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    verify(files={path.name:data.digest(path)})
            with self.assertRaises(ValueError):
                verify()

    def test_wrong_stage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"arrays").mkdir()
            for stage, lock, cuts in (("train","a"*64,None), ("dev","a"*64,None), ("fit",None,None),
                                      ("fit","b"*64,"d"*64)):
                with self.assertRaises(ValueError):
                    seal.seal(root, root, stage, "f"*64, "1"*64, "2"*64, lock, cuts)


if __name__ == "__main__":
    unittest.main()
