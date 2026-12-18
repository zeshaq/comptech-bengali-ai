"""No scans or model weights. Verify masked-slot, schedule and replay invariants."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import hand_common102_decode as d


class Blind(unittest.TestCase):
    def test_sign_and_repetition(self):
        a = {24:np.array([[[1]], [[2]], [[3]]], np.uint8)}
        b = {24:np.array([[[1]], [[3]], [[3]]], np.uint8)}
        x = [{24:np.zeros((3,6,165), np.float32)} for _ in range(3)]
        y = deepcopy(x)
        sizes = {24:3}
        self.assertEqual(d.parity(a,b,x,y,sizes), dict(unchanged=2,changed=1,repeated=1,
                         comparisons=9, unchanged_bytes=6*6*165*4, control_bytes=9*6*165*4,
                         equal_after_mask=3, repeated_logit_differences=0))
        y[0][24][1,0,0] = -0.
        self.assertEqual(d.parity(a,b,x,y,sizes)["repeated_logit_differences"], 1)
        y[0][24][2,0,0] = -0.
        with self.assertRaisesRegex(ValueError, "Unmodified"):
            d.parity(a,b,x,y,sizes)

    def test_preserved_slot_order(self):
        with TemporaryDirectory() as tmp, patch.multiple(d, SIZES={24:3}, N=3):
            root = Path(tmp)
            path = root/"images_24.npy"
            a = np.full((3,48,24), 255, np.uint8)
            a[:, 10, 12] = [15, 15, 80]
            def write():
                with path.open("wb") as out:
                    np.lib.format.write_array(out, a, version=(1,0), allow_pickle=False)
                path.chmod(0o600)
                entry = dict(width=24,n=3,sha256=d.digest(path))
                doc = dict(version="v", n=3, buckets=[entry])
                receipt = root/"hashes.json"
                receipt.write_text(json.dumps(doc,sort_keys=True,separators=(",",":"))+"\n")
                receipt.chmod(0o600)
                return d.digest(receipt)
            pin = write()
            self.assertTrue(np.array_equal(d.images(root,pin,"v")[24], a))
            with self.assertRaisesRegex(ValueError, "layout"):
                d.images(root,pin,"other")
            with path.open("ab") as stream:
                stream.write(b"\0")
            with self.assertRaises(ValueError):
                d.images(root,pin,"v")
            a[-1, 15, -8] = 1
            with self.assertRaisesRegex(ValueError, "margins"):
                d.images(root,write(),"v")

    def test_metadata(self):
        doc = dict(inputs="a"*64, source="b"*64, sources={"reader":"b"*64},
                   files={"output":"c"*64}, probe_sha256="d"*64, malformed=3,
                   start="2026-12-18T00:00:02+00:00", max_rss_kib=42, elapsed_seconds=5.,
                   prep_seconds=.1, load_seconds=.2, warmup_seconds=.3, model="Both",
                   batches=[dict(width=24,n=3,seconds=1.,copy_seconds=.2)])
        def review(row, arm):
            return d.check_summary(doc,row,arm,row["inputs"],row["source"],row["sources"])
        with patch.object(d,"SIZES",{24:3}):
            review(dict(doc,elapsed_seconds=4.),"control")
            changed = dict(doc,inputs="1"*64,files={"output":"f"*64},malformed=1)
            review(changed,"common")
            with self.assertRaises(ValueError):
                review(changed,"control")
            for mutation in (dict(probe_sha256="0"*64),dict(model="Other"),dict(unexpected=True),
                             dict(files={"other":"f"*64}),dict(malformed=True)):
                with self.assertRaises(ValueError):
                    review(dict(changed,**mutation),"common")

    def test_sources(self):
        self.assertEqual(d.digest(Path(d.old.__file__)),d.PREVIOUS)
        self.assertEqual(d.digest(d.seal.CODE/"COMMON102.md"),d.PROTOCOL)
        self.assertEqual(d.digest(d.seal.CODE/"observe102.py"),d.OBSERVER)
        self.assertEqual(len(d.obs._slots(d.SIZES)),1409)


if __name__ == "__main__":
    unittest.main()
