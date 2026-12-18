"""Exercise privately generated fixtures under a separate seed and fake exclusion data."""
from collections import Counter
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, ImageChops, ImageOps

import numeral_testset as probe


def value_hash(text):
    raw = "".join(str(int(c)) for c in text if c.isdecimal())
    return sha256(raw.encode("ascii")).hexdigest()


class NumeralTest(unittest.TestCase):
    def setUp(self):
        seed = patch.object(probe, "VERSION", "unit-seed")
        seed.start()
        self.addCleanup(seed.stop)

    def test_prior_requires_exact_sorted_digests(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "prior"
            data = "".join(f"{i:064x}\n" for i in range(25701)).encode()
            path.write_bytes(data)
            with self.assertRaises(ValueError):
                probe.prior(path)
            with patch.object(probe, "PRIOR_SHA", sha256(data).hexdigest()):
                self.assertEqual(len(probe.prior(path)), 25701)
            bad = data[:65] + data[:-65]
            path.write_bytes(bad)
            with patch.object(probe, "PRIOR_SHA", sha256(bad).hexdigest()), self.assertRaises(ValueError):
                probe.prior(path)

    def test_balance_and_values(self):
        blocked = {value_hash(next(probe.groups(set()))[3][0])}
        seen = set(blocked)
        for smoke, count in ((True, 16), (False, 512)):
            rows = list(probe.groups(blocked, smoke))
            self.assertEqual(len({g[0] for g in rows}), count)
            self.assertEqual(Counter(r[2] for r in rows), {s: count // 16 for s in probe.STYLES})
            if not smoke:
                self.assertEqual(Counter((r[1], r[2]) for r in rows),
                                 {(f, s): 4 for f in probe.FAMILIES for s in probe.STYLES})
            for _, family, _, values, vi, si in rows:
                self.assertNotEqual(vi, si)
                a, b = values
                positions = [i for i, c in enumerate(a) if c.isdecimal()]
                self.assertLess(si, len(positions))
                self.assertEqual([i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y],
                                 [positions[vi]])
                for t in values:
                    h = value_hash(t)
                    self.assertGreaterEqual(int(h[:2], 16), 192)
                    self.assertNotIn(h, seen)
                    seen.add(h)
                    if family == "date":
                        datetime.strptime(t, "%d/%m/%Y")
                    elif family == "time":
                        datetime.strptime(t, "%H:%M:%S")
                    elif family == "leading_zero":
                        self.assertTrue(t.startswith("0"))
                    elif family == "repeated":
                        self.assertIsNotNone(re.search(r"([0-9])\1\1", t))
        self.assertEqual(len(seen), 1 + 32 + 1024)

    def test_character_coverage(self):
        self.assertEqual(len(probe.fonts()), 8)
        alphabet = probe.digits + probe.BENGALI + probe.ascii_uppercase + "-/:.,"
        for style in probe.STYLES:
            shapes = set()
            for c in alphabet:
                mask, y, _ = probe.glyph(style, c)
                shapes.add((mask.size, y, mask.tobytes()))
            self.assertEqual(len(shapes), len(alphabet))

    def test_isolated_pixels(self):
        for _, _, style, values, vi, si in probe.groups(set(), smoke=True):
            geometry = probe.layout(values[0], style)
            positions = [i for i, c in enumerate(values[0]) if c.isdecimal()]
            rows = {}
            for k, text in enumerate(values):
                for script in probe.SCRIPTS:
                    label = probe.spelling(text, script, si)
                    self.assertEqual(value_hash(label), value_hash(text))
                    for j, p in enumerate(positions):
                        expected = script.startswith("bengali") != (script.endswith("_flip") and si == j)
                        self.assertEqual(label[p] in probe.BENGALI, expected)
                    raw, box = probe.raster(label, style, geometry)
                    image = Image.open(BytesIO(raw))
                    self.assertEqual(image.size, geometry[0])
                    self.assertEqual(list(ImageOps.invert(image).getbbox()), box)
                    rows[k, script] = image
            edges = [((0, s), (1, s), vi) for s in probe.SCRIPTS]
            edges += [((k, s), (k, s + "_flip"), si) for s in ("ascii", "bengali") for k in (0, 1)]
            for a, b, index in edges:
                changed = ImageChops.difference(rows[a], rows[b]).getbbox()
                lo, hi = geometry[2][positions[index]]
                self.assertTrue(changed and lo <= changed[0] < changed[2] <= hi)

    @patch.object(probe, "prior", return_value=set())
    def test_blind_stage_and_reconstruction(self, _):
        with TemporaryDirectory() as d:
            root = Path(d) / "private"
            summary = probe.prepare(root, None, smoke=True)
            self.assertEqual(summary["images"], 128)
            self.assertEqual(probe.prepare(root, None, smoke=True, verify=True), summary)
            with self.assertRaises(FileExistsError):
                probe.prepare(root, None, smoke=True)
            rows = [json.loads(x) for x in (root / "inputs/manifest.jsonl").read_bytes().splitlines()]
            refs = [json.loads(x) for x in (root / "manifest.jsonl").read_bytes().splitlines()]
            self.assertEqual(len({r["id"] for r in rows}), 128)
            self.assertEqual(rows, sorted(rows, key=lambda r: r["id"]))
            for r, ref in zip(rows, refs, strict=True):
                self.assertEqual(set(r), {"id", "img", "image_sha256", "width", "height"})
                self.assertEqual(r, {k: ref[k] for k in r})
                self.assertEqual(r["img"], r["id"] + ".png")
                raw = (root / "inputs" / r["img"]).read_bytes()
                self.assertEqual(r["id"], sha256(raw).hexdigest())
                self.assertEqual(r["id"], r["image_sha256"])
                self.assertEqual(ref["variant"], ref["value_member"] + "_" + ref["script"])
                self.assertFalse(ref["blank"])
                self.assertEqual([w["text"] for w in ref["words"]], [ref["label"]])
            for path in (root / "manifest.jsonl", root / "inputs" / rows[0]["img"], root / "inputs/extra"):
                original = path.read_bytes() if path.exists() else None
                path.write_bytes(b"tampered")
                with self.assertRaises(ValueError):
                    probe.prepare(root, None, smoke=True, verify=True)
                if original:
                    path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
