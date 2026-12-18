"""Synthetic receipts for the paired automatic handwriting study."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import hand_observe67 as obs
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "regex"}:
        raise
    obs = None


@unittest.skipUnless(obs is not None, "NumPy and regex needed")
class ObservationTests(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(obs.TAGS, ("original-1217", "both-1217", "original-1218", "both-1218",
                                    "both-1219", "original-1219"))
        self.assertEqual(len(set(obs.SLOTS)), 1499)
        self.assertEqual(sum(w > 1024 for w, _ in obs.SLOTS), 6)
        parts = [dict(width=w, n=min(32, n-i), seconds=.01, copy_seconds=.001)
                 for w, n in obs.COUNTS.items() for i in range(0, n, 32)]
        self.assertEqual([x["n"] for x in parts if x["n"] < 32], [18, 17, 18, 5, 1])
        r = dict(batches=parts, warmup_seconds=.1, load_seconds=.2, prep_seconds=.01,
                 peak_allocated=12, peak_reserved=13, malformed=0)
        self.assertAlmostEqual(obs.durations(r)["forward"], .50)
        parts[-1]["n"] = True
        with self.assertRaises(ValueError):
            obs.durations(r)
        parts.pop()
        with self.assertRaises(ValueError):
            obs.durations(r)

    def test_check_argmax(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(obs, "COUNTS", {1280: 1}))
        self.enterContext(patch.object(obs, "SLOTS", ((1280, 0),)))
        data = np.zeros((1, 320, 165), np.float32)
        data[0, (0, 1, 319), 9] = 1
        file = folder/"logits_1280.npy"
        np.save(file, data)
        text = dict(bucket=1280, slot=0, ids=[9, 9])
        trace = dict(bucket=1280, slot=0, path=data[0].argmax(-1).tolist(), malformed=0)
        out = folder/"predictions.jsonl"
        out.write_bytes(obs.seal.encode(text))
        (folder/"paths.jsonl").write_bytes(obs.seal.encode(trace))

        def verify():
            return obs.inspect(folder, dict(files={x.name: obs.digest(x) for x in folder.iterdir()}, malformed=0))

        self.assertEqual(verify()[1280].shape, data.shape)
        for ids in ([9], [9, 9.0], [9, 1]):
            out.write_bytes(obs.seal.encode(dict(text, ids=ids)))
            with self.assertRaises(ValueError):
                verify()
        out.write_bytes(obs.seal.encode(text))
        data[0, -1, 9] = 0
        np.save(file, data)
        with self.assertRaisesRegex(ValueError, "Greedy"):
            verify()
        with file.open("ab") as f:
            f.write(b"x")
        with self.assertRaisesRegex(ValueError, "Trailing"):
            verify()

    def test_long_rows(self):
        lm = obs.beam.CharacterLM([bytes([9, 9]), bytes([1, 9])])
        for steps in (128, 320, 384):
            # A deterministic label repeated on each side of a blank interval.
            x = np.zeros((3, steps, 165), dtype=np.float32)
            x[:, :, 0] = 40
            x[:, (0, 1, -1), 9] = 80
            y = obs.one(x, lm)
            self.assertEqual(y, {k: [9, 9] for k in obs.replay.KEYS})
        with self.assertRaises(ValueError):
            obs.one(np.zeros((3, 321, 165), dtype=np.float32), lm)

    def test_reference_free_binding(self):
        self.enterContext(patch.object(obs, "SLOTS", ((512, 0),)))
        rows = [dict(bucket=512, slot=0, raw={k: [1] for k in obs.replay.KEYS})]
        expected = obs.seal.encode(dict(bucket=512, slot=0, ids=[1]))
        pin = sha256(expected).hexdigest()
        records = {t: dict(files={"predictions.jsonl": pin}) for t in obs.TAGS}
        obs.traces(rows, records, "original")
        for val in (True, 0, 165, 2):
            rows[0]["raw"]["logical-1218"] = [val]
            with self.assertRaises(ValueError):
                obs.traces(rows, records, "original")
