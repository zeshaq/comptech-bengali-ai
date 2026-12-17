"""Synthetic fixtures only. Exercise both the word masks and saved blind manifests."""
from collections import Counter
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageChops, features

import render
import vocabulary as v


class Vocabulary(unittest.TestCase):
    def test_closed_alphabet_and_held_words(self):
        words = []
        self.assertEqual(len(v.ALPHABET), len(set(v.ALPHABET)))
        for dev in (False, True):
            split = v.pools(dev)
            self.assertEqual(len(split), 12)
            self.assertTrue(all(split.values()))
            for (lang, _), group in split.items():
                self.assertTrue(all(render.language(t) == lang and t == v.nfc(t) for t in group))
            forms = {t for group in split.values() for t in group}
            coverage = Counter(c for t in forms for c in set(t))
            self.assertFalse(set(coverage) - set(v.ALPHABET))
            for letter in set(v.BN_LETTERS + "abcdefghijklmnopqrstuvwxyz"):
                self.assertGreaterEqual(coverage[letter], 1 if dev else 6)
            words.append({t.casefold() for t in forms})
        self.assertTrue(words[0].isdisjoint(words[1]))

    def test_numbers_and_calendar_dates(self):
        rng = random.Random(733)
        for lang in ("bn", "en"):
            for dev in (False, True):
                for role in "DMRQV":
                    for _ in range(32):
                        value = v.number(rng, lang, role, dev)
                        self.assertEqual(v.held(value), dev)
                        self.assertEqual(render.language(value), lang)
                        self.assertFalse(set(value) - set(v.ALPHABET))
                        if role == "R":
                            self.assertEqual(int(value.lstrip("#")[0]), 0)
                        if role == "D":
                            if "/" in value:
                                d, m, y = map(int, value.split("/"))
                            else:
                                y, m, d = map(int, value.split("-"))
                            date(y, m, d)


@unittest.skipUnless(features.check("raqm") and all(p.exists() for p, _ in render.FONTS.values()),
                     "needs RAQM and all four Noto faces")
class Render(unittest.TestCase):
    def test_required_font_glyphs(self):
        render.verify_fonts()
        for lang, family in render.FONTS:
            font = render.face(lang, family, 32)
            chars = v.BN_LETTERS + v.BN_DIGITS + v.PUNCT if lang == "bn" else v.ascii_letters + v.digits + v.PUNCT[:-2]

            def ink(text):
                mask = font.getmask(text, language=lang)
                return mask.size, bytes(mask)

            missing = ink("\u0378")
            for c in set(chars):
                self.assertNotEqual(ink(c), missing, (lang, family, c))

    def test_mask_keeps_marks_and_repeated_words_separate(self):
        tokens = [v.nfc("দৃঢ়"), "ফ্রেম", "ফ্রেম", "৳০৮.২৫", "Veil", "007"]
        for i in range(12):
            image, words, _ = render.render(tokens, "train", i)
            self.assertEqual([w["text"] for w in words], tokens)
            self.assert_ink(image, words, "train", i)
        for invalid in ([""], ["x y"], ["☃"], ["a"] * 8):
            with self.assertRaises(ValueError):
                render.render(invalid, "train", 0)

    def assert_ink(self, image, words, split, index):
        paper, _ = render.background(image.size, split, index)
        delta = ImageChops.difference(paper, image)
        previous = 0
        for word in words:
            l, t, r, b = word["box"]
            self.assertTrue(previous < l < r < image.width and 0 < t < b < image.height)
            previous = r
            self.assertEqual(delta.crop(word["box"]).getbbox(), (0, 0, r - l, b - t))
            delta.paste(0, word["box"])
        self.assertIsNone(delta.getbbox())

    def test_smoke_and_blinding(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "out"
            render.prepare(root, smoke=True)
            meta = json.loads((root / "summary.json").read_bytes())
            repeats = Path(tmp) / "repeat"
            render.prepare(repeats, smoke=True)
            self.assertEqual((root / "summary.json").read_bytes(), (repeats / "summary.json").read_bytes())
            with self.assertRaises(FileExistsError):
                render.prepare(root, smoke=True)
            seen, previous = set(), set()
            for split, (n_blank, n_single, n_multi) in render.SMOKE.items():
                folder = root / split
                report = meta["splits"][split]
                self.assertEqual(report["manifest_sha256"], render.digest(folder / "manifest.jsonl"))
                private = (folder / "manifest.jsonl").read_bytes().splitlines()
                blind = (folder / "inputs/manifest.jsonl").read_bytes().splitlines()
                self.assertEqual(len(private), n_blank + n_single + 6 * n_multi)
                labels, hashes, tokens = set(), set(), set()
                lengths = Counter()
                for i, (a, b) in enumerate(zip(private, blind, strict=True)):
                    row, item = json.loads(a), json.loads(b)
                    self.assertEqual(item.keys(), {"id", "img", "image_sha256", "width", "height"})
                    self.assertEqual({k: row[k] for k in item}, item)
                    path = folder / "inputs" / item["img"]
                    sha = render.digest(path)
                    hashes.add(sha)
                    self.assertEqual((item["id"], item["img"], item["image_sha256"]), (sha, sha + ".png", sha))
                    with Image.open(path) as image:
                        self.assertEqual((image.mode, image.size), ("L", (item["width"], item["height"])))
                        self.assertLessEqual(image.width, 1440)
                        self.assertLessEqual(image.height, 108)
                        pixels = image.size, sha256(image.tobytes()).digest()
                        self.assertNotIn(pixels, seen)
                        seen.add(pixels)
                        self.assert_ink(image, row["words"], split, i)
                    text = [w["text"] for w in row["words"]]
                    self.assertEqual(row["label"], " ".join(text))
                    self.assertEqual(row["blank"], not text)
                    lengths[len(text)] += 1
                    tokens.update(text)
                    if text:
                        label = sha256(row["label"].encode()).hexdigest()
                        if len(text) > 1:
                            self.assertNotIn(label, labels)
                        labels.add(label)
                self.assertTrue(previous.isdisjoint(tokens))
                previous.update(tokens)
                self.assertEqual([lengths[i] for i in range(8)], [n_blank, n_single] + [n_multi] * 6)
                for name, values in (("labels", labels), ("images", hashes)):
                    self.assertEqual((folder / f"{name}.sha256").read_text().splitlines(), sorted(values))


if __name__ == "__main__":
    unittest.main()
