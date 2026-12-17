"""Run authentication tests using artificial receipts."""
import json
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import retention_study as study
else:
    import retention_study as study


class Transfers(unittest.TestCase):
    def test_bind_both_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            root = parent/"dev-parent"
            root.mkdir()
            prediction = root/"predictions.jsonl"
            summary = root/"summary.json"
            prediction.write_bytes(b"[]\n")
            row = dict(tag="parent", model_sha256=study.reader.PARENT, input_sha256=study.reader.SPLITS["dev"][2],
                       score_kind="ctc", n=2176, torch="2.8.0+cu128", gpu=study.reader.GPU, cuda="12.8", batch=32,
                       predictions_sha256=study.reader.digest(prediction), lock_sha256=study.LOCK, mode="standard",
                       split="dev", scripts=study.SOURCES, batch_seconds=[.05]*68, seconds=3.41, regions=0,
                       peak_allocated_mib=2., peak_reserved_mib=2., timestamp="2026-12-17T11:22:33+00:00")

            def bind():
                summary.write_text(json.dumps(row))
                (parent/"dev-parent.hashes").write_text("".join(
                    f"{study.reader.digest(p)}  {p.name}\n" for p in (summary, prediction)))

            def load():
                return study.receipt(parent, root.name, "dev", "parent", study.reader.PARENT, False)

            bind()
            self.assertEqual(load()[0], prediction)
            summary.write_bytes(summary.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                load()
            for k, value in (("tag", "control-1217"), ("mode", "field"), ("batch_seconds", [.05]),
                             ("seconds", 2.), ("input_sha256", "0"*64), ("model_sha256", "a"*64)):
                original, row[k] = row[k], value
                bind()
                with self.subTest(key=k), self.assertRaises(ValueError):
                    load()
                row[k] = original
            prediction.write_bytes(b"changed")
            bind()
            with self.assertRaises(ValueError):
                load()
