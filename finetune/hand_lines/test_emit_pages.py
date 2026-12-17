"""Invented CTC images, with device and memory reporting replaced by CPU doubles."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

READY = all(find_spec(x) for x in ("torch", "safetensors", "numpy"))
if READY:
    import numpy as np
    import torch
    import emit_pages as page


@unittest.skipUnless(READY, "Requires PyTorch, NumPy and safetensors")
class PageTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.shape = {512: 33, 1536: 1}
        self.enterContext(patch.object(page, "BUCKETS", self.shape))
        for w, n in self.shape.items():
            x = np.full((n, 48, w), 255, dtype=np.uint8)
            x[:, 20, 40] = np.arange(n)
            np.save(self.root/f"images_{w}.npy", np.stack(sorted(x, key=lambda a: page.sha256(a).digest())))
        self.first = self.root/"images_512.npy"
        self.seal()

    def seal(self):
        pin = self.root/"hashes.json"
        pin.write_text(json.dumps({x.name: page.net.digest(x) for x in self.root.glob("*.npy")}))
        self.enterContext(patch.object(page, "INPUTS", page.net.digest(pin)))

    def test_order_tails_and_paths(self):
        self.assertEqual(page.TAGS, ("original-1217", "both-1217", "original-1218", "both-1218",
                                     "both-1219", "original-1219"))
        data = page.arrays(self.root)

        class Known(torch.nn.Module):
            def forward(self, x):
                out = torch.zeros(len(x), x.shape[-1]//4, 165)
                out[:, :2, 3] = 1.
                out[:, -1, 3] = 2.
                return out
        self.enterContext(patch.object(torch.Tensor, "cuda", lambda x: x))
        for name in ("synchronize", "reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved"):
            self.enterContext(patch.object(torch.cuda, name, return_value=1))
        info = page.observe(Known().eval(), data, self.root)
        self.assertEqual([b["n"] for b in info["batches"]], [32, 1, 1])
        self.assertEqual((info["n"], info["malformed"]), (34, 0))
        self.assertEqual(np.load(self.root/"logits_1536.npy").shape, (1, 384, 165))
        self.assertEqual(json.loads((self.root/"predictions.jsonl").read_text().splitlines()[-1]),
                         dict(bucket=1536, slot=0, ids=[3, 3]))
        for name, pin in info["files"].items():
            self.assertEqual(page.net.digest(self.root/name), pin)

    def test_reject_changed_rasters(self):
        x = np.load(self.first)
        damaged = x.copy()
        damaged[0, 0, -1] = 0
        for bad in (x[::-1], x[:-1], x.astype("int8"), x[:1].repeat(len(x), 0), damaged):
            np.save(self.first, bad)
            self.seal()
            with self.assertRaises(ValueError):
                page.arrays(self.root)

    def test_integrity(self):
        with self.first.open("ab") as f:
            f.write(b"!")
        with self.assertRaisesRegex(ValueError, "digest"):
            page.arrays(self.root)
        self.seal()
        with self.assertRaisesRegex(ValueError, "Trailing"):
            page.arrays(self.root)
        (self.root/"metadata").touch()
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            page.arrays(self.root)
