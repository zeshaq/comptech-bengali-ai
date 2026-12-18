"""Private-data-free tests for the paired grid generator and receipt."""
from collections import Counter
from copy import deepcopy
from importlib.util import find_spec
from io import BytesIO
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if find_spec("numpy") and find_spec("PIL"):
    from PIL import Image, ImageChops
    import numpy as np
    if __package__:
        from . import grid62 as g
    else:
        import grid62 as g
else:
    g = None


@unittest.skipUnless(g, "Requires Pillow and NumPy")
class GridTests(unittest.TestCase):
    def test_factor_balance(self):
        cases = [g.design(i) for i in range(32)]
        self.assertEqual(len({s["group"] for s in cases}), 32)
        factors = ("shape", "tilt", "control", "face", "size", "hole", "wrap", "joined", "leading")
        for s in cases:
            s["joined"] = s["span"] != [1, 1]
        for a, b in combinations(factors, 2):
            counts = Counter((str(c[a]), str(c[b])) for c in cases)
            self.assertEqual(len(counts), len({x for x, y in counts}) * len({y for x, y in counts}))
            self.assertEqual(len(set(counts.values())), 1)
        self.assertEqual(Counter(tuple(c["span"]) for c in cases), {(1, 2):8, (2, 1):8, (1, 1):16})
        blanks = {(s["tilt"], s["ruled"]) for s in cases if s["control"] == "blank"}
        self.assertEqual(len(blanks), 8)

    def test_all_slots_once(self):
        for i in range(32):
            meta = g.design(i)
            slots = np.zeros(meta["shape"], dtype=int)
            anchors = []
            for cell, span, n in g.owners(meta):
                a, b = cell
                h, w = span
                self.assertTrue(0 <= n <= 2)
                slots[a:a+h, b:b+w] += 1
                anchors.append(cell)
            self.assertTrue(np.all(slots == 1))
            self.assertEqual(anchors, sorted(anchors))

    def test_opaque_zero_alias(self):
        pool = {k:set() for k in ("words", "values", "families", "labels", "images")}
        target = "০১৬8৩২"
        self.assertTrue(g.guards.admissible(target, pool))
        pool["values"].add(g.key("00016832"))
        self.assertFalse(g.guards.admissible(target, pool))
        pool["values"].clear()
        pool["words"].add(g.key("০০০১৬৮৩২"))
        self.assertFalse(g.guards.admissible(target, pool))

    def test_frozen_stage_and_tampering(self):
        files = {"inputs/manifest.jsonl": b"blind", "inputs/one.png": b"png",
                 "refs.json": b"local", "summary.json": b"receipt"}
        with TemporaryDirectory() as tmp, patch.object(g, "build", return_value=(files, ["page"])):
            lab = Path(tmp)
            root = lab/"grid"
            pin = g.stage(root, lab)
            with self.assertRaises(ValueError):
                g.stage(root, lab)
            self.assertEqual(g.verify(root, pin, lab), ["page"])
            for name, before in files.items():
                (root/name).write_bytes(before+b"x")
                with self.assertRaises(ValueError):
                    g.verify(root, pin, lab)
                (root/name).write_bytes(before)
            (root/"inputs/extra").write_bytes(b"extra")
            with self.assertRaises(ValueError):
                g.verify(root, pin, lab)

    @unittest.skipUnless(find_spec("gi"), "Requires local HarfBuzz shaping checks")
    def test_ink_and_surroundings(self):
        pool = {k:set() for k in ("words", "values", "families", "labels", "images")}
        decks = g.names(pool)
        meta = g.design(31)
        contents = g.content(meta, decks, pool, set())
        data = {p["view"]:(p, Image.open(BytesIO(raw))) for p, blind, raw in g.pages(meta, contents)}
        self.assertEqual(set(data), set(g.VIEWS))
        first, plain = data["grid"]
        title, extra = data["surround"]
        self.assertEqual(first["lines"], title["lines"][1:-1])
        self.assertEqual(title["lines"][0]["role"], "title")
        self.assertEqual(title["lines"][-1]["role"], "footer")
        self.assertEqual(first["lines"][0]["ref"], first["lines"][-1]["ref"])
        self.assertNotEqual(first["lines"][0]["cell"], first["lines"][-1]["cell"])
        self.assertTrue(plain.size == extra.size)
        w, h = plain.size
        delta = ImageChops.difference(plain, extra)
        self.assertIsNone(delta.crop((0, 146, w, h-146)).getbbox())
        self.assertIsNotNone(delta.getbbox())
        for line in first["lines"]:
            for x, y, r, b in line["word_boxes"]:
                inside = np.asarray(plain)[y:b, x:r] < first["paper"]
                self.assertTrue(inside[0].any() and inside[-1].any() and inside[:, 0].any() and inside[:, -1].any())
        rotated, image = data["both"]
        # Independently invert the declared tilt on the continuous polygon coordinates.
        z = np.exp(1j*np.deg2rad(rotated["angle"]))
        center = complex(w/2, h/2)
        for line in rotated["lines"]:
            for rect, quad in zip(line["word_boxes"], line["words"], strict=True):
                x, y, r, b = rect
                want = np.array([complex(x,y), complex(r,y), complex(r,b), complex(x,b)])
                got = np.array([(complex(a,c)-center)*z+center for a,c in quad])
                np.testing.assert_allclose(want, got, atol=1e-7, rtol=0)
                x0, y0 = np.floor(np.min(quad, axis=0)).astype(int)
                x1, y1 = np.ceil(np.max(quad, axis=0)).astype(int)
                self.assertLess(np.asarray(image)[y0:y1, x0:x1].min(), 100)


if __name__ == "__main__":
    unittest.main()
