"""Independent raster-edge and blinded-export checks. No model or private data."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageChops, features

import spotting_pages as pages


def occupied_edges(crop, x, y):
    """Return the outer corners of every nonempty row in full-page coordinates."""
    for row in range(crop.height):
        box = crop.crop((0, row, crop.width, row + 1)).getbbox()
        if box:
            for column in (box[0], box[2]):
                for edge in (row, row + 1):
                    yield x + column, y + edge


@unittest.skipUnless(features.check("raqm"), "needs RAQM")
class SpottingPages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name) / "pages"
        cls.digests = pages.prepare(cls.root)
        cls.inputs = cls.root / "inputs"
        cls.manifest = [json.loads(s) for s in (cls.inputs / "manifest.jsonl").read_bytes().splitlines()]
        cls.refs = json.loads((cls.root / "refs.json").read_bytes())

    def test_blind_unique_reproducible_and_private(self):
        self.assertEqual(pages.prepare(self.root.parent / "repeat"), self.digests)
        self.assertEqual(self.root.stat().st_mode & 0o777, 0o700)
        self.assertEqual({f.name for f in self.root.iterdir()}, {"inputs", "refs.json"})
        self.assertEqual({f.name for f in self.inputs.iterdir()},
                         {"manifest.jsonl", *(r["img"] for r in self.manifest)})
        self.assertEqual(len({r["id"] for r in self.manifest}), 28)
        for row, ref in zip(self.manifest, self.refs, strict=True):
            path = self.inputs / row["img"]
            key = sha256(path.read_bytes()).hexdigest()
            self.assertEqual(row, dict(id=key, img=key + ".png", image_sha256=key))
            self.assertEqual(ref["id"], key)
            with Image.open(path) as image:
                self.assertEqual((image.format, image.mode, image.info), ("PNG", "L", {}))
                self.assertEqual(image.size, (ref["width"], ref["height"]))
                self.assertLessEqual(image.width * image.height, 1_000_000)

    def test_design_and_order(self):
        self.assertEqual(Counter(r["kind"] for r in self.refs),
                         dict(plain=6, mixed=6, grid=6, tilted=6, blank=4))
        all_text = Counter()
        for ref in self.refs:
            kind, lines = ref["kind"], ref["lines"]
            labels = [line["ref"] for line in lines]
            all_text.update(labels)
            self.assertEqual(len(labels), dict(plain=5, mixed=5, grid=6, tilted=4, blank=0)[kind])
            centers = []
            for line in lines:
                text = line["ref"]
                self.assertGreater(len(text.split()), 1)
                self.assertRegex(text, "[অ-হ]")
                if kind == "mixed":
                    for pattern in ("[a-zA-Z]", "০[০-৯]+", "0[0-9]+"):
                        self.assertRegex(text, pattern)
                x, y = zip(*line["quad"])
                centers.append((sum(x) / 4, sum(y) / 4))
            if kind == "grid":
                self.assertEqual(len(set(labels)), 5)
                for left, right in zip(centers[::2], centers[1::2]):
                    self.assertLess(left[0], right[0])
                    self.assertAlmostEqual(left[1], right[1], delta=1)
                centers = centers[::2]
            self.assertTrue(all(a[1] < b[1] for a, b in zip(centers, centers[1:])))
        self.assertEqual(Counter(all_text.values()), {1: 108, 2: 6})

    def test_all_ink_is_enclosed_once_and_every_edge_is_tight(self):
        for ref in self.refs:
            with Image.open(self.inputs / (ref["id"] + ".png")) as image:
                if ref["kind"] == "blank":
                    self.assertIn(image.tobytes(), [pages.paper("blank", i).tobytes() for i in range(4)])
                    continue
                ink = ImageChops.difference(image, pages.paper(ref["kind"], 0))
            previous = []
            for line in ref["lines"]:
                q = line["quad"]
                self.assertEqual(len(q), 4)
                self.assertTrue(all(0 <= x <= ink.width and 0 <= y <= ink.height for x, y in q))
                self.assertLess(q[0][0], q[1][0])
                self.assertLess(q[0][1], q[3][1])
                self.assertEqual(q[0][1] != q[1][1], ref["kind"] == "tilted")
                xs, ys = zip(*q)
                a, b, c, d = math.floor(min(xs)), math.floor(min(ys)), math.ceil(max(xs)), math.ceil(max(ys))
                for l, t, r, bottom in previous:
                    self.assertTrue(c <= l or d <= t or r <= a or bottom <= b)
                previous.append((a, b, c, d))
                points = list(occupied_edges(ink.crop((a, b, c, d)), a, b))
                self.assertTrue(points)
                for (x, y), (x1, y1) in zip(q, q[1:] + q[:1]):
                    dx, dy = x1 - x, y1 - y
                    # All occupied pixel cells are on the interior side of every edge.
                    gap = min(dx * (v - y) - dy * (u - x) for u, v in points) / math.hypot(dx, dy)
                    self.assertGreaterEqual(gap, 0)
                    self.assertLess(gap, 0.0001)
                ink.paste(0, (a, b, c, d))
            self.assertIsNone(ink.getbbox())

    def test_selected_fonts_cover_the_new_labels(self):
        for name in pages.FONTS:
            face = pages.face(name, 38)

            def signature(char):
                glyph = face.getmask(char)
                return glyph.size, bytes(glyph)

            missing = signature(chr(0x10ffff))
            chars = {ch for ref in self.refs for line in ref["lines"] for ch in line["ref"]
                     if not ch.isspace() and (name == "HindSiliguri" or ref["kind"] != "mixed")}
            self.assertFalse({ch for ch in chars if signature(ch) == missing})

    def test_rejects_missing_and_overflowing_ink(self):
        with self.assertRaisesRegex(ValueError, "Empty or clipped"):
            pages.raster(" ", pages.face("HindSiliguri", 38), 0)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            pages.render("grid", 0, ("লাল " * 30,))
