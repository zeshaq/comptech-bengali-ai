"""Standalone CPU tests for the hand46 diagnostic, using only invented examples."""
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, ImageChops

import hand_negative as panel


class Negatives(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = panel.panel()
        cls.summary = json.loads(cls.files["summary.json"])
        cls.inputs = list(map(json.loads, cls.files["inputs/manifest.jsonl"].splitlines()))
        cls.refs = list(map(json.loads, cls.files["manifest.jsonl"].splitlines()))

    def test_pairing_blind_inventory_and_hashes(self):
        self.assertEqual(set(self.files), {"summary.json", "manifest.jsonl", "inputs/manifest.jsonl",
                                         *("inputs/" + row["img"] for row in self.inputs)})
        self.assertEqual(len(self.files), 259)
        self.assertEqual(len(self.inputs), 256)
        self.assertEqual([r["id"] for r in self.inputs], sorted({r["id"] for r in self.refs}))
        for field, name in (("inputs_sha256", "inputs/manifest.jsonl"), ("manifest_sha256", "manifest.jsonl")):
            self.assertEqual(self.summary[field], sha256(self.files[name]).hexdigest())
        for info, ref in zip(self.inputs, self.refs, strict=True):
            self.assertEqual(set(info), {"id", "img", "image_sha256", "width", "height"})
            self.assertEqual(set(ref), {"id", "group", "view", "label", "kind", "size"})
            self.assertEqual(info["id"], ref["id"])
            self.assertEqual(info["img"], info["id"] + ".png")
            self.assertEqual(info["image_sha256"], info["id"])
            self.assertEqual(info["id"], sha256(self.files["inputs/" + info["img"]]).hexdigest())

    def test_class_purity_and_numeric_inventory(self):
        kinds = ("latin", "bangla", "ascii", "mixed", "symbols", "punctuation", "marks", "blank")
        counts = Counter(r["kind"] for r in self.refs)
        self.assertEqual(counts, {k: 32 for k in kinds})
        self.assertEqual(counts, self.summary["counts"])
        self.assertEqual((self.summary["negatives"], self.summary["mixed"]), (224, 32))
        values, scripts = set(), set()
        for r in self.refs:
            key, s = r["kind"], r["label"]
            self.assertEqual(any(c in "০১২৩৪৫৬৭৮৯" for c in s), key == "mixed")
            self.assertEqual(s == "", key in ("marks", "blank"))
            if key in ("ascii", "mixed"):
                self.assertTrue(s.isdecimal())
                self.assertTrue(any(c.isascii() for c in s))
                values.add("".join(str(int(c)) for c in s))
                if key == "mixed":
                    scripts.update(s)
            if s:
                self.assertEqual([k for k in kinds if panel.valid_literal(k, s)], [key])
        self.assertEqual(len(values), 32)
        self.assertEqual(scripts, set("0123456789০১২৩৪৫৬৭৮৯"))
        for kind, bad in (("latin", "X0"), ("bangla", "অ২"), ("ascii", "৯"), ("mixed", "৭৮"),
                          ("mixed", "1১!"), ("mixed", "1١"), ("symbols", "..."), ("blank", " ")):
            self.assertFalse(panel.valid_literal(kind, bad))

    def test_ink_geometry_and_paired_views(self):
        pairs, layout, pixels = defaultdict(list), defaultdict(Counter), set()
        for item, ref in zip(self.inputs, self.refs, strict=True):
            with Image.open(BytesIO(self.files["inputs/" + item["img"]])) as im:
                self.assertEqual((im.format, im.mode, im.size), ("PNG", "L", (item["width"], item["height"])))
                pixels.add((im.size, sha256(im.tobytes()).digest()))
                paper = im.getpixel((0, 0))
                layout[ref["kind"]][im.size, paper, ref["view"]] += 1
                bounds = ImageChops.difference(im, Image.new("L", im.size, paper)).getbbox()
                self.assertEqual(bounds is None, ref["kind"] == "blank")
                if bounds:
                    x, y, u, v = bounds
                    self.assertGreaterEqual(min(x, y, im.width-u, im.height-v), 5)
                    self.assertGreater(paper-im.getextrema()[0], 70)
                pairs[ref["group"]].append((ref["kind"], ref["label"], paper, ref["view"], ref["size"]))
        self.assertEqual(len(pixels), 256)
        self.assertEqual(len(pairs), 128)
        self.assertTrue(all(plan == layout["blank"] for plan in layout.values()))
        self.assertEqual(Counter(paper for _, paper, _ in layout["blank"]), {255: 16, 241: 16})
        for rows in pairs.values():
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0][:3], rows[1][:3])
            self.assertEqual({r[3:] for r in rows}, {("small", 28), ("large", 42)})

    def test_fresh_owner_only_and_read_only_verification(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / "panel"
            stamp = panel.stage(root)
            self.assertEqual(stamp, sha256(self.files["summary.json"]).hexdigest())
            self.assertTrue(all(p.stat().st_mode & 0o077 == 0 for p in root.rglob("*")))
            with self.assertRaises(FileExistsError):
                panel.stage(root)
            self.assertEqual(panel.stage(root, verify=True), stamp)
            extra = root / "inputs/unexpected"
            extra.touch()
            with self.assertRaises(ValueError):
                panel.stage(root, verify=True)
            extra.unlink()
            path = root / "inputs" / self.inputs[0]["img"]
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                panel.stage(root, verify=True)
            self.assertEqual(path.read_bytes(), b"changed")

    def test_font_guard(self):
        with patch.object(panel, "FONT_SHA", "a" * 64), self.assertRaises(ValueError):
            panel.panel()


if __name__ == "__main__":
    unittest.main()
