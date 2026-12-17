"""Training-only unit and render checks. No real corpus or evaluation data."""
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, ImageChops, features

import syllables as s


def shaping_available():
    if not features.check("raqm") or not find_spec("gi") or not all(p.exists() for p, _ in s.FONTS.values()):
        return False
    try:
        import gi
        gi.require_version("HarfBuzz", "0.0")
    except ValueError:
        return False
    return True


class TrainingScheduleTests(unittest.TestCase):
    def test_balanced_focus_positions_across_all_fonts_and_lengths(self):
        tasks = s.schedule()
        self.assertEqual(len(tasks), 60000)
        self.assertEqual(len(set(s.SIMPLE)), 35)
        self.assertEqual(len(set(s.SIGNS)), 11)
        self.assertEqual(len(s.schedule(True)), 512)
        self.assertEqual(len(s.JOINS), 120)
        self.assertEqual(len({t.base for t in s.schedule(True)}), 167)
        counts = Counter((t.face, t.length, t.base, t.sign) for t in tasks)
        slots = defaultdict(Counter)
        for t in tasks:
            slots[t.base, t.sign, t.length][t.slot] += 1
        for face in s.FONTS:
            for n in range(2, 6):
                for base in (*s.SIMPLE, *s.JOINS):
                    for mark in s.SIGNS:
                        self.assertEqual(counts[face, n, base, mark], 2)
                for vowel in s.VOWELS:
                    self.assertEqual(counts[face, n, vowel, ""], 28)
                self.assertEqual(counts[face, n, "ৎ", ""], 32)
        for (base, _, length), observed in slots.items():
            self.assertEqual(set(observed), set(s.positions(base, length)))
            self.assertLessEqual(max(observed.values()) - min(observed.values()), 1)

    def test_all_cores_are_distinct_and_obey_the_templates(self):
        seen, characters = set(), set()
        suffixes, prefixes = Counter(), Counter()
        signs = list(s.SIGNS)
        for task, parts, label in s.generate(s.schedule(), set()):
            core = label.strip(s.vocab.PUNCT)
            self.assertEqual(core, "".join(parts))
            self.assertNotIn(core, seen)
            seen.add(core)
            self.assertEqual(s.vocab.nfc(label), label)
            self.assertLessEqual(len(label), 20)
            self.assertEqual(len(parts), task.length)
            self.assertEqual(parts[task.slot], task.base + task.sign)
            self.assertFalse(set("ড়ঢ়য়\u200c\u200d\u25cc") & set(label))
            self.assertFalse(set(" \n\t") & set(label))
            for i, unit in enumerate(parts):
                if unit in s.VOWELS:
                    self.assertEqual(i, 0)
                elif unit == "ৎ":
                    self.assertEqual(i, len(parts) - 1)
                else:
                    without_modifier = unit.rstrip("ঁংঃ")
                    self.assertLessEqual(len(unit) - len(without_modifier), 1)
                    base = without_modifier.rstrip("".join(signs))
                    self.assertIn(without_modifier[len(base):], signs)
                    self.assertTrue(base in s.SIMPLE or base in s.JOINS)
                    self.assertIn(i, s.positions(base, len(parts)))
            characters.update(label)
            prefixes.update(label[:1] if label[0] in s.vocab.PUNCT else "")
            suffixes.update(label[-1:] if label[-1] in s.vocab.PUNCT else "")
        self.assertEqual(len(seen), 60000)
        self.assertTrue(set(s.vocab.BN_LETTERS) <= characters <= set(s.vocab.ALPHABET))
        self.assertFalse(seen & set(s.JOINS.values()))
        self.assertTrue(set("('#") <= prefixes.keys())
        self.assertTrue(set(")'।,.:!?") <= suffixes.keys())

    def test_surface_and_bare_exclusions(self):
        schedule = s.schedule(True)
        forbidden = set()
        for _, _, label in s.generate(schedule, set()):
            if label != label.strip(s.vocab.PUNCT):
                forbidden.add(s.checksum(label if len(forbidden) % 2 else label.strip(s.vocab.PUNCT)))
        self.assertGreater(len(forbidden), 40)
        for _, _, label in s.generate(schedule, forbidden):
            self.assertFalse({s.checksum(label), s.checksum(label.strip(s.vocab.PUNCT))} & forbidden)

    def test_hash_list_integrity(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "hashes"
            path.write_bytes((b"a" * 64 + b"\n") * 2)
            with self.assertRaises(ValueError):
                s.exclusions([path], s.render.digest(path))
            path.write_bytes(b"a" * 64 + b"\n")
            with self.assertRaises(ValueError):
                s.exclusions([path], s.DENY_WORDS)


@unittest.skipUnless(shaping_available(), "local RAQM, HarfBuzz GI and Noto required")
class RenderTests(unittest.TestCase):
    def test_unjoined_and_missing_glyph_rejection(self):
        for name in s.FONTS:
            shaper = s.Shaper(name)
            shaper.check()
            for invalid in ("ক্", "◌", chr(0x10ffff)):
                with self.assertRaises(ValueError):
                    shaper.glyphs(invalid)

    def test_blind_stage_and_real_ink(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            words, images = root / "words", root / "images"
            words.write_bytes(b"a" * 64 + b"\n")
            images.write_bytes(b"b" * 64 + b"\n")
            dest = root / "smoke"
            with patch.multiple(s, DENY_WORDS=s.render.digest(words), DENY_IMAGES=s.render.digest(images)):
                s.prepare(dest, [words], [images], True)
                with self.assertRaises(ValueError):
                    s.prepare(dest, [words], [images], True)
            meta = json.loads((dest / "summary.json").read_bytes())
            self.assertEqual(meta["alphabet"], s.vocab.ALPHABET)
            self.assertEqual(len(meta["alphabet"]), 146)
            self.assertEqual(list(meta["splits"]), ["train"])
            stats = meta["splits"]["train"]
            self.assertEqual(stats["families"], dict.fromkeys(s.FONTS, 128))
            self.assertEqual(stats["lengths"], {"1": 512})
            train = dest / "train"
            public = train / "inputs"
            self.assertEqual(stats["manifest_sha256"], s.render.digest(train / "manifest.jsonl"))
            self.assertEqual(stats["inputs_sha256"], s.render.digest(public / "manifest.jsonl"))
            labels = list(map(json.loads, (train / "manifest.jsonl").read_bytes().splitlines()))
            anon = list(map(json.loads, (public / "manifest.jsonl").read_bytes().splitlines()))
            hashes, surfaces = set(), set()
            for i, (row, item) in enumerate(zip(labels, anon, strict=True)):
                key = item["id"]
                self.assertEqual(item, dict(id=key, image_sha256=key, img=key + ".png",
                                            width=row["width"], height=row["height"]))
                self.assertEqual(row, dict(item, blank=False, words=row["words"], label=row["label"]))
                word, = row["words"]
                self.assertEqual(word["text"], row["label"])
                surfaces.add(s.checksum(word["text"]))
                path = public / item["img"]
                self.assertEqual(sha256(path.read_bytes()).hexdigest(), key)
                hashes.add(key)
                with Image.open(path) as img:
                    self.assertEqual((img.format, img.mode), ("PNG", "L"))
                    self.assertEqual(img.size, (item["width"], item["height"]))
                    self.assertLessEqual(img.width, 1440)
                    self.assertLessEqual(img.height, 108)
                    paper, _ = s.render.background(img.size, "train", i)
                    self.assertEqual(list(ImageChops.difference(img, paper).getbbox()), word["box"])
            self.assertEqual(len(hashes), 512)
            self.assertEqual(len(surfaces), 512)
            for key, expected in (("labels", surfaces), ("images", hashes)):
                self.assertEqual((train / (key + ".sha256")).read_text().splitlines(), sorted(expected))


if __name__ == "__main__":
    unittest.main()
