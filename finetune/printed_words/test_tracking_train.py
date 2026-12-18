import copy
from collections import defaultdict
from random import Random
import unittest

import numpy as np
from PIL import features
import tracking_train as tr


def example():
    return dict(face="Sans", size=32, paper=246, pen=40, words=["Line", None, "নাম"],
                pair=["১2৩4৫", "০6৭8৯"], outer=[13, 14], compact=3, inc=4, subtract=[0, 2, 5, 7])


class Training(unittest.TestCase):
    def test_matching(self):
        row = example()
        for track in (False, True):
            words = tr.spacing(row, track, True)
            single = tr.spacing(row, track, False)
            self.assertEqual(sum(words), sum(single))
            self.assertEqual(words[4]-single[4], 4)
            self.assertEqual(sum(x < y for x, y in zip(words, single)), 4)
        self.assertEqual(tr.spacing(row, False, True)[4], tr.spacing(row, True, False)[4])
        for invalid in ([1, 1, 2, 3], [0, 1, 4, 6], [0, 1, 2, 9], [-1], []):
            with self.assertRaises(ValueError):
                tr.spacing(dict(row, subtract=invalid), False, True)

    def test_guarded(self):
        rng = Random(48)
        seen = set()
        for script in tr.t.SCRIPTS:
            for leading in (True, False):
                for mirror in (True, False):
                    a, b = tr.draw(rng, defaultdict(set), seen, script, leading, mirror, True)
                    self.assertEqual(int(a[0]) == 0, leading)
                    self.assertEqual(int(a) == int(b), mirror)
                    keys = tr.t.values(a, b)
                    self.assertTrue(keys.isdisjoint(seen))
                    self.assertTrue(all(int(k[:2], 16) in tr.BAND for k in keys))
                    seen.update(keys)
                    self.assertIn(tr.t.key((a+b).translate(tr.t.cw.TO_ASCII)), keys)

    @unittest.skipUnless(features.check("raqm"), "RAQM required for rendering")
    def test_measured(self):
        row = example()
        results = [tr.observe(row, i >= 2, i % 2) for i in range(4)]
        proofs = [p for _, p in results]
        tr.verify_group(proofs)
        for (line, a), (other, b) in (results[:2], results[2:]):
            for i in (0, -1):
                self.assertEqual(a["boxes"][i], b["boxes"][i])
                x, y, u, v = a["boxes"][i]
                np.testing.assert_array_equal(line.pixels[y:v, x:u], other.pixels[y:v, x:u])
            self.assertEqual(sum(a["flags"]), 2)
            self.assertEqual(sum(b["flags"]), 3)
        corrupt = copy.deepcopy(proofs)
        corrupt[2]["flags"][0] = not corrupt[2]["flags"][0]
        with self.assertRaises(ValueError):
            tr.verify_group(corrupt)


if __name__ == "__main__":
    unittest.main()
