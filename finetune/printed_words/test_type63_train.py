"""Independent invariants of the synthetic training design, without lab inputs."""
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
import tempfile
import unittest

import numpy as np
from PIL import features

import type63_train as t


class TestAssignment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plans = t.design()

    def test_balance(self):
        cells = defaultdict(Counter)
        letters = Counter()
        for task, flag in self.plans:
            cell = cells[task.script, task.role, task.face, task.size]
            cell.update(n=1, changed=flag, zero=task.leading, repeated=task.repeat)
            letters[task.letter] += 1
        self.assertEqual(len(cells), 384)
        for (_, pos, _, _), c in cells.items():
            self.assertEqual(c, Counter(n=32, changed=16, zero=0 if pos == "start" else 12, repeated=8))
        self.assertEqual(sorted(letters.values()), [236]*36+[237]*16)
        self.assertEqual(self.plans, t.design())

    def test_proposals(self):
        rng = Random(774)
        for task, _ in self.plans:
            label = t.propose(task, rng)
            digits = [int(c) for c in label if c.isdecimal()]
            self.assertEqual((len(label), len(digits)), (task.n, task.n-1))
            self.assertEqual(label[task.index], task.letter)
            self.assertEqual(digits[0] == 0, task.leading)
            if task.leading:
                self.assertNotEqual(digits[1], 0)
            if task.repeat:
                self.assertTrue(any(a.isdecimal() and b.isdecimal() and int(a) == int(b)
                                    for a, b in zip(label, label[1:])))
            self.assertEqual({c.isascii() for c in label if c.isdecimal()},
                             {"ascii": {True}, "bengali": {False}}.get(task.script, {True, False}))

    def test_fonts(self):
        for task, _ in self.plans:
            (a, b), (c, d) = t.faces(task, False), t.faces(task, True)
            self.assertEqual(b, d)
            self.assertEqual(b is None, task.script == "ascii")
            self.assertEqual(a.replace("NotoSans", "Lato").replace("NotoSerif", "LiberationSerif"), c)
            self.assertEqual(a.endswith("-Bold"), task.face.endswith("-Bold"))

    def test_new_inventory(self):
        label = "৮৮9z1234"
        pool = t.panel.inventory()
        t.panel.merge(pool, t.panel.keys(label))
        for split in t.panel.BANDS:
            for variant in (label, "889Z1234", "00088a91234", "৮৮৯১Q২৩৪"):
                self.assertFalse(t.panel.admissible(variant, pool, split))

    @unittest.skipUnless(features.check("raqm"), "Requires RAQM")
    def test_export(self):
        t.old.preflight()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            panel = self.plans[:96]
            data = t.export(root, panel, t.panel.inventory())
            same = np.array([not flag for _, flag in panel])
            for col in ("word_images", "targets", "frames", "sizes"):
                a, b = (np.load(root/(name+"."+col+".npy"), allow_pickle=False) for name in t.ARMS)
                if col == "word_images":
                    self.assertTrue(np.array_equal((a == b).all(axis=(1, 2)), same))
                elif col == "frames":
                    self.assertTrue(np.array_equal(a[same], b[same]))
                else:
                    self.assertTrue(np.array_equal(a, b))
            self.assertEqual(data["unique"]["images"], 192-int(same.sum()))
            self.assertEqual(data["unique"]["labels"], 96)
            for name, h in data["files"].items():
                self.assertEqual(t.digest(root/name), h)


if __name__ == "__main__":
    unittest.main()
