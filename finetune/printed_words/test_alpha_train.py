"""CPU-only synthetic fixtures. Do not use a real manifest or prior values."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import alpha_train as a


def blank_guard():
    return {k: set() for k in ("values", "words", "labels", "images", "families")}


class PairedLetters(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a.preflight()
        cls.design = a.schedule()
        cls.items = a.plans(cls.design[:96], blank_guard())

    def test_stratification(self):
        cells = defaultdict(list)
        for t in self.design:
            cells[t.face, t.size, t.script, t.role].append(t)
            self.assertEqual(t.role, "start" if not t.index else "end" if t.index == t.n-1 else "interior")
            if t.leading:
                self.assertGreater(t.n, 7)
            if t.script == "block":
                self.assertTrue(2 <= t.block <= t.n-2)
        self.assertEqual(len(cells), 384)
        for (_, _, script, role), tasks in cells.items():
            self.assertEqual((len(tasks), len({t.letter for t in tasks})), (32, 32))
            self.assertEqual(sum(t.leading for t in tasks), 0 if role == "start" else 12)
            self.assertEqual(sum(t.repeat for t in tasks), 8)
            if script in ("block", "alternating"):
                self.assertEqual(sum(t.bengali_first for t in tasks), 16)
        self.assertEqual(Counter(Counter(t.letter for t in self.design).values()), {236: 36, 237: 16})
        self.assertEqual(Counter(Counter(t.n for t in self.design).values()), {2457: 2, 2458: 3})
        self.assertEqual(a.schedule(), self.design)

    def test_keys_and_scripts(self):
        self.assertEqual(a.key(a.render.encode(a.tracking.PINS)), a.PINS)
        self.assertEqual([a.reserved(f"{i:02x}"+"0"*62) for i in (63, 64, 95, 96)], [False, True, True, False])
        self.assertEqual(a.values("০0L২3"), {a.key("0023"), a.key("23")})
        seen = set()
        for t, (number, alpha) in self.items:
            self.assertTrue(number.isdecimal() and alpha[t.index] == t.letter)
            self.assertEqual([i for i, c in enumerate(number) if c != alpha[i]], [t.index])
            switches = sum(i.isascii() != j.isascii() for i, j in zip(number, number[1:]))
            self.assertEqual(switches, {"block": 1, "alternating": t.n-1}.get(t.script, 0))
            if t.repeat:
                self.assertTrue(any(c.isdecimal() and d.isdecimal() and int(c) == int(d)
                                    for c, d in zip(alpha, alpha[1:])))
            for text in (number, alpha):
                raw = "".join(str(int(c)) for c in text if c.isdecimal())
                self.assertEqual(len(raw) - len(raw.lstrip("0")), int(t.leading))
                keys = {sha256(s.encode()).hexdigest() for s in (raw, raw.lstrip("0"))}
                self.assertTrue(all(64 <= int(k[:2], 16) < 96 for k in keys) and keys.isdisjoint(seen))
                seen.update(keys)

    def test_blocking_and_pair_validation(self):
        task, (number, alpha) = self.items[0]
        for field, forbidden in (("words", a.key(alpha.swapcase())),
                                 ("families", a.tracking.spacing.family(alpha)), ("labels", a.key(alpha))):
            guards = blank_guard()
            guards[field].add(forbidden)
            self.assertFalse(a.allowed(alpha, guards))
            self.assertNotEqual(a.plans([task], guards)[0][1], (number, alpha))
        for code in (number, alpha):
            for h in a.values(code):
                guards = blank_guard()
                guards["values"].add(h)
                self.assertNotEqual(a.plans([task], guards)[0][1], (number, alpha))
        with self.assertRaisesRegex(ValueError, "pair spelling"):
            a.draw(task, (number, number), 0)

    def test_exact_unchanged_pixels_and_boxes(self):
        for i, (task, labels) in enumerate(self.items):
            pair, meta = a.draw(task, labels, i)
            images = [np.asarray(im) for im, _ in pair]
            x, y = meta["slot"]
            diff = images[0] != images[1]
            self.assertFalse(diff[:, :x].any() or diff[:, y:].any())
            self.assertTrue(diff[:, x:y].any())
            paper, _ = a.render.background((meta["width"], meta["height"]), "train", i)
            for image, (_, word) in zip(images, pair, strict=True):
                yy, xx = np.nonzero(image != np.asarray(paper))
                self.assertEqual(word["box"], [xx.min(), yy.min(), xx.max()+1, yy.max()+1])

    def test_export_matches_original_recognizer_path(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            report = a.export(base, self.items, blank_guard())
            self.assertEqual(len(report["files"]), 13)
            arrays = {}
            for name, h in report["files"].items():
                p = base/name
                self.assertEqual(h, sha256(p.read_bytes()).hexdigest())
                if name.endswith(".npy"):
                    matrix = np.load(p, allow_pickle=False)
                    dtype, shape = a.SCHEMA[name.split(".")[1]]
                    self.assertTrue(matrix.flags.c_contiguous and matrix.dtype == dtype)
                    self.assertEqual(matrix.shape, (len(self.items), *shape))
                    arrays[name[:-4]] = matrix
                if name.endswith(".sha256"):
                    inventory = p.read_text().splitlines()
                    self.assertEqual(sorted(set(inventory)), inventory)
                    self.assertEqual(len(inventory), report["unique"][p.stem])
            ledger = (base/"pairs.jsonl").read_bytes().splitlines()
            for i, (item, raw) in enumerate(zip(self.items, ledger, strict=True)):
                row = json.loads(raw)
                self.assertEqual(row["index"], i)
                pair, _ = a.draw(*item, i)
                for arm, (im, word) in zip(a.ARMS, pair, strict=True):
                    text = word["text"]
                    self.assertEqual(row[arm]["rasters_sha256"], sha256(im.tobytes()).hexdigest())
                    line = a.ink.Line.observe(np.asarray(im))
                    box, = line.regions([False]*len(line.gaps))
                    crop, frames = line.word(box)
                    self.assertTrue(np.array_equal(crop, arrays[arm+".word_images"][i]))
                    self.assertEqual(frames, arrays[arm+".frames"][i])
                    self.assertEqual(len(text), arrays[arm+".sizes"][i])
                    ids = arrays[arm+".targets"][i]
                    self.assertFalse(ids[len(text):].any())
                    self.assertEqual(text, "".join(a.ALPHABET[j-1] for j in ids[:len(text)]))
                    self.assertGreaterEqual(math.ceil(frames/1.12), len(text) +
                                            sum(c == d for c, d in zip(text, text[1:])))

    def test_reject_duplicates_and_untrusted_output(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "fresh"):
                a.prepare(Path(tmp), Path(tmp))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                a.export(Path(tmp), self.items[:1]*2, blank_guard())


if __name__ == "__main__":
    unittest.main()
