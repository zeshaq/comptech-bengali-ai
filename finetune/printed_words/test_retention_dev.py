"""CPU tests using only invented diagnostics and synthetic exclusion files."""
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import retention_dev as dev


def bounds(mask):
    y, x = np.nonzero(mask)
    return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]


class MatchedFields(unittest.TestCase):
    def test_numeric_partition(self):
        self.assertEqual(dev.numeric_key("০L12"), dev.label_hash("012"))
        self.assertNotEqual(dev.numeric_key("০L12"), dev.numeric_key("12"))
        self.assertIsNone(dev.numeric_key("word"))
        lo, hi = "bf" + "0"*62, "c0" + "0"*62
        self.assertTrue(dev.eligible({lo}, set()))
        self.assertFalse(dev.eligible({hi}, set()))
        self.assertFalse(dev.eligible({lo, hi}, set()))
        self.assertFalse(dev.eligible({lo}, {lo}))

    def test_grammar_and_grouping(self):
        groups = list(dev.plans(set(), set()))
        self.assertEqual(groups, list(dev.plans(set(), set())))
        self.assertEqual(len({p["group"] for p, _ in groups}), 1024)
        self.assertEqual(Counter((p["kind"], p["face"], p["size"]) for p, _ in groups),
                         Counter({(k, f, s): 16 for k in dev.VIEWS for f, s in dev.STYLES}))
        values, labels = set(), set()
        for plan, texts in groups:
            kind, index, sites = plan["kind"], plan["index"], plan["switches"]
            self.assertEqual(len(dev.VIEWS[kind]), len(texts))
            self.assertEqual(len({len(t) for t in texts}), 1)
            self.assertIn(index, sites)
            self.assertEqual(sorted(set(sites)), sites)
            new = {dev.numeric_key(t) for t in texts} - {None}
            self.assertTrue(dev.eligible(new, values))
            values.update(new)
            for text in texts:
                self.assertNotIn(text.casefold(), labels)
                labels.add(text.casefold())
            if kind == "number":
                self.assertEqual(len(new), 1)
                a, b, c, d = texts
                self.assertTrue(a.isascii() and a.isdecimal() and 6 <= len(a) <= 10)
                self.assertEqual(b, a.translate(dev.OTHER))
                self.assertEqual(d, c.translate(dev.OTHER))
                self.assertTrue(set(c) & set(dev.BN) and set(c) & set(dev.digits))
                self.assertEqual([i for i, (x, y) in enumerate(zip(a, c)) if x != y], sites)
                continue
            self.assertEqual(sites, [index])
            self.assertEqual(len({t[:index]+t[index+1:] for t in texts}), 1)
            if kind == "substitution":
                self.assertEqual(len(new), 2)
                self.assertIn("".join(t[index] for t in texts[:3]), dev.PROFILES)
                self.assertEqual(texts[2][index].translate(dev.OTHER), texts[3][index])
                self.assertTrue(all((t[:index]+t[index+1:]).isdecimal() for t in texts))
            else:
                self.assertFalse(new)
                self.assertTrue(all(t.isalpha() and t.isascii() and 5 <= len(t) <= 9 for t in texts))
        self.assertEqual((len(labels), len(values)), (3072, 768))

    def test_deny_short_numeric_or_case_variant(self):
        first = {}
        for plan, texts in dev.plans(set(), set()):
            first.setdefault(plan["kind"], texts)
        word = dev.label_hash(first["ordinary"][0].upper())
        shortened = dev.numeric_key(first["substitution"][1])
        self.assertNotEqual(shortened, dev.numeric_key(first["substitution"][2]))
        for _, texts in dev.plans({word}, {shortened}):
            self.assertFalse(any(dev.label_hash(t.upper()) == word
                                 or dev.numeric_key(t) == shortened for t in texts))

    def test_visible_edits(self):
        selected = set()
        for plan, texts in dev.plans(set(), set()):
            key = plan["kind"], plan["face"], plan["size"]
            if key in selected:
                continue
            selected.add(key)
            views = list(dev.draw(plan, texts))
            for image, slots, word in views:
                pixels = np.asarray(image)
                self.assertEqual(bounds(pixels != pixels[0, 0]), word["box"])
                self.assertEqual(len(slots), len(word["text"]))
                line = dev.ink.Line.observe(pixels)
                box, = line.regions([False]*len(line.gaps))
                self.assertEqual(line.targets([word]), [False]*len(line.gaps))
                self.assertGreaterEqual(line.word(box)[1], len(word["text"]))
                for l, t, r, b in slots:
                    self.assertTrue(line.ink[t:b, l:r].any())
                    self.assertEqual(bounds(pixels[t:b, l:r] != pixels[0, 0]), [0, 0, r-l, b-t])
            for (a, boxes, word), (b, other, alt) in combinations(views, 2):
                self.assertEqual(a.size, b.size)
                diff = np.asarray(a) != np.asarray(b)
                for i, (x, y) in enumerate(zip(word["text"], alt["text"], strict=True)):
                    if x == y:
                        self.assertEqual(boxes[i], other[i])
                        continue
                    left = min(boxes[i][0], other[i][0])
                    right = max(boxes[i][2], other[i][2])
                    self.assertTrue(diff[:, left:right].any())
                    diff[:, left:right] = False
                self.assertFalse(diff.any())

    def test_pinned_guards(self):
        one, two = sorted([dev.label_hash("a"), dev.label_hash("b")])
        with TemporaryDirectory() as directory:
            f = Path(directory) / "hashes"
            for lines in ([one, two], [one, one], [two, one], ["a", "b"]):
                raw = ("\n".join(lines)+"\n").encode()
                f.write_bytes(raw)
                with patch.dict(dev.GUARDS, {"words": (dev.digest(raw), 2)}):
                    if lines == [one, two]:
                        self.assertEqual(dev.guard(f, "words"), {one, two})
                        f.write_bytes(dev.stream([one]))
                    with self.assertRaises(ValueError):
                        dev.guard(f, "words")

    def test_fresh_private_stage_and_exact_verification(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "private"
            files = {"summary.json": b"{}\n", "inputs/manifest.jsonl": b""}
            pin = dev.stage(path, files)
            self.assertEqual(pin, dev.stage(path, files, verify=True))
            with self.assertRaises(FileExistsError):
                dev.stage(path, files)
            metadata = path / "summary.json"
            metadata.chmod(0o644)
            with self.assertRaises(ValueError):
                dev.stage(path, files, verify=True)
            metadata.chmod(0o600)
            metadata.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                dev.stage(path, files, verify=True)
            metadata.write_bytes(files["summary.json"])
            (path / "inputs/other").touch()
            with self.assertRaises(ValueError):
                dev.stage(path, files, verify=True)


if __name__ == "__main__":
    unittest.main()
