"""Exercise eligibility and private staging using invented masks. No source files needed."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, ImageChops, ImageDraw

import hand_numbers_set as hs


def shape(index=0):
    mask = Image.new("L", (38, 52))
    ImageDraw.Draw(mask).ellipse((0, 0, 37, 51), outline=255, width=3 + index % 4)
    return mask


class HandNumbersTest(unittest.TestCase):
    def test_targets(self):
        labels = hs.words()
        self.assertEqual(hs.digest(hs.encode(labels)), "0a20dac99692e086be49ff31ddfc928ba9d2f4aeed9141f257d3e44dc1a98b1e")
        self.assertEqual(len(labels), 570)
        for length, count in hs.COUNTS.items():
            seq = [s for s in labels if len(s) == length]
            self.assertEqual(len(seq), count)
            for pos in range(length):
                self.assertEqual(Counter(s[pos] for s in seq), {d: count // 10 for d in hs.DIGITS})
        self.assertEqual(sum(len(s) > 1 and s[0] == hs.DIGITS[0] for s in labels), 48)
        self.assertEqual(sum(len(s) > len(set(s)) for s in labels), 200)
        self.assertEqual(sum(len(set(s)) for s in labels), 1800)
        previous = set(hs.original.targets()) | set(hs.transfer.targets())
        self.assertTrue(all(s not in previous for s in labels if len(s) > 1))

    def test_exclusions(self):
        forms = [{k: ((i * 100 + k).to_bytes(32), (i * 100 + k + 1000000).to_bytes(32), None)
                  for k in range(51, 61)} for i in range(1875)]
        def stamp(groups):
            return hs.digest(b"".join(g[k][0] for g in groups for k in range(51, 61)))

        expected = hs.Random(hs.VERSION + "/forms").sample(forms[1300:], 570)
        with patch.object(hs, "ORIGINAL_SHA", stamp(forms[:800])), \
             patch.object(hs.transfer, "SELECTED_SHA", stamp(forms[800:1300])), \
             patch.object(hs, "SELECTION_SHA", stamp(expected)):
            result = hs.select(forms)
            self.assertTrue(result == expected)
            for idx in (0, 1):
                old = expected[0][51]
                changed = list(old)
                changed[idx] = forms[1 + idx * 800][60][idx]
                expected[0][51] = tuple(changed)
                with self.assertRaisesRegex(ValueError, "Duplicate source"):
                    hs.select(forms)
                expected[0][51] = old
            forms[1000], forms[1001] = forms[1001], forms[1000]
            with self.assertRaises(ValueError):
                hs.select(forms)

    def test_views(self):
        for i in range(30):
            glyphs = [shape(j) for j in range(1 + i % 6)]
            views = hs.render(i, glyphs)
            self.assertEqual(set(views), set(hs.VIEWS))
            self.assertEqual(len({v.size for v in views.values()}), 1)
            normal, faint, small, blank = [views[k] for k in hs.VIEWS]
            self.assertTrue(all(232 <= v <= 252 for v in blank.getdata()))
            self.assertIsNone(ImageChops.subtract(normal, faint).getbbox())
            self.assertTrue(ImageChops.subtract(faint, normal).getbbox())
            self.assertEqual(len({v.tobytes() for v in views.values()}), 4)
            self.assertTrue(all(v.mode == "L" for v in views.values()))
            dims = hs.geometry(views)
            self.assertLessEqual(dims["fit_width"], 288)
            self.assertLessEqual(dims["fit_height"], 48)
            self.assertLess(dims["small_height"], dims["normal_height"])
            self.assertEqual(small.tobytes(), hs.render(i, glyphs)["small"].tobytes())

    def test_private_stage(self):
        with TemporaryDirectory() as d, patch.object(hs.original, "inventory", return_value=[]), \
             patch.object(hs, "select", return_value=[None] * 3), \
             patch.object(hs, "words", return_value=[hs.DIGITS[:i] for i in (1, 3, 6)]), \
             patch.object(hs, "N", 3), patch.object(hs, "mask", side_effect=lambda g, c: shape(int(c))):
            root = Path(d) / "stage"
            signature = hs.prepare(Path(d), root)
            self.assertEqual(hs.prepare(Path(d), root, verify=True), signature)
            with self.assertRaises(FileExistsError):
                hs.prepare(Path(d), root)
            blind = [json.loads(s) for s in (root / "inputs/manifest.jsonl").read_bytes().splitlines()]
            refs = [json.loads(s) for s in (root / "manifest.jsonl").read_bytes().splitlines()]
            self.assertEqual(len(set(r["id"] for r in blind)), 12)
            self.assertEqual(len(set(r["group"] for r in refs)), 3)
            self.assertEqual((root / "manifest.jsonl").stat().st_mode & 0o777, 0o600)
            for info, ref in zip(blind, refs, strict=True):
                self.assertEqual(set(info), {"id", "img", "image_sha256", "width", "height"})
                self.assertEqual({k: ref[k] for k in info}, info)
                self.assertEqual(set(ref) - info.keys(), {"label", "group", "view"})
                self.assertEqual(ref["view"] == "blank", not ref["label"])
                path = root / "inputs" / info["img"]
                self.assertEqual(sha256(path.read_bytes()).hexdigest(), info["id"])
                self.assertEqual(info["id"], info["image_sha256"])
                self.assertEqual(path.name, info["id"] + ".png")
            path.write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                hs.prepare(Path(d), root, verify=True)


if __name__ == "__main__":
    unittest.main()
