"""Synthetic-only checks for the paired numeral supplement."""
from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
import unittest

from PIL import ImageChops

import numeral_train as nt


class NumeralTrain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = nt.plans(set(), set(), True)

    def test_split_preserves_leading_zero_digits(self):
        self.assertEqual(nt.key("৳০০,1.২০"), sha256(b"00120").hexdigest())
        self.assertEqual(nt.key("০-০১২০"), nt.key("#00/120"))
        self.assertNotEqual(nt.key("01"), nt.key("1"))
        self.assertTrue(nt.train_bucket("bf"+"ff"*31))
        self.assertFalse(nt.train_bucket("c0"+"00"*31))
        with self.assertRaisesRegex(ValueError, "Missing"):
            nt.key("-")

    def test_equal_components_and_complements(self):
        self.assertEqual(self.rows, nt.plans(set(), set(), True))
        values, strata = defaultdict(set), Counter()
        chars = [Counter(), Counter()]
        for plan, orientation in self.rows:
            pair = plan.labels(orientation)
            key = nt.key(plan.surface)
            self.assertTrue(nt.train_bucket(key))
            self.assertEqual({key}, {nt.key(w) for w in pair})
            values[key].add(orientation)
            strata[plan.role, plan.face, plan.size, plan.pattern] += 1
            for i, word in enumerate(pair):
                self.assertEqual(len({c.isascii() for c in word if c.isdecimal()}), i+1)
                self.assertEqual(re.sub(r"\d", "0", word), re.sub(r"\d", "0", plan.surface))
                chars[i].update(word)
                self.assertEqual(len(word), len(plan.surface))
                self.assertLessEqual(len(word), 20)
                for a, b in zip(word, plan.labels(1-orientation)[i], strict=True):
                    self.assertEqual(a != b, a.isdecimal())
        self.assertEqual(len(values), 768)
        self.assertTrue(all(v == {0, 1} for v in values.values()))
        self.assertEqual(len(strata), 768)
        self.assertEqual(set(strata.values()), {2})
        self.assertEqual(*chars)
        self.assertTrue(all(chars[0][a] == chars[0][b] > 0 for a, b in zip(nt.ASCII, nt.vocab.BN_DIGITS)))

    def test_directed_neighbors_and_templates(self):
        rng = random.Random(909)
        pairs = set()
        for i in range(100):
            value, pivot = nt.candidate(rng, "neighbors", i)
            pairs.add(value[pivot-1:pivot+1])
            for pattern in nt.PATTERNS:
                changes = nt.switches(rng, pattern, len(value), pivot)
                self.assertEqual(len({pivot-1, pivot} & set(changes)), 1)
            repeated, _ = nt.candidate(rng, "repeat", i)
            self.assertRegex(repeated, r"(\d)\1")
            fields = re.split("[-./]", nt.candidate(rng, "date", i)[0])
            date(*map(int, fields if len(fields[0]) == 4 else reversed(fields)))
            self.assertTrue(nt.candidate(rng, "leading", i)[0].startswith("0"))
        self.assertEqual(len(pairs), 100)

    def test_prior_values_and_spelling_hashes(self):
        first, second = self.rows[0][0], self.rows[1][0]
        blocked = nt.key(first.surface)
        word = second.labels(0)[1]
        guarded = nt.plans({nt.sy.checksum(word)}, {blocked}, True)
        self.assertNotIn(blocked, {nt.key(plan.surface) for plan, _ in guarded})
        self.assertNotIn(word, {w for plan, orientation in guarded for w in plan.labels(orientation)})

    def test_exact_ink_on_each_face_and_size(self):
        for i, face in enumerate(nt.sy.FONTS):
            for j, size in enumerate(nt.render.SIZES):
                example = nt.Example("reference", face, size, "isolated", "#000-4477", (2,))
                rows = list(nt.draw(example, i % 2, 8*i+j))
                self.assertEqual(rows[0][0].size, rows[1][0].size)
                self.assertNotEqual(rows[0][0].tobytes(), rows[1][0].tobytes())
                for image, word, style in rows:
                    paper, name = nt.render.background(image.size, "train", 8*i+j)
                    self.assertEqual(name, style)
                    self.assertEqual(word["box"], list(ImageChops.difference(image, paper).getbbox()))
                    pixels, frames, slack = nt.observe(image, word)
                    self.assertEqual(pixels.shape, (32, 256))
                    self.assertLessEqual(frames, 64)
                    self.assertGreaterEqual(slack, 0)

    def test_invalid_sources_or_storage(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaisesRegex(ValueError, "fresh output"):
                nt.prepare(folder, folder, folder, True)
            (folder / "words.sha256").write_text("0"*64 + "\n")
            with self.assertRaisesRegex(ValueError, "frozen exclusion"):
                nt.prepare(folder / "new", folder, folder, True)
            self.assertFalse((folder / "new").exists())


if __name__ == "__main__":
    unittest.main()
