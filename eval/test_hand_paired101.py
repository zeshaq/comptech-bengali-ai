"""Small exhaustive edit paths, repeated conjuncts, and assignment strata."""
from itertools import product
import unittest

from . import hand_paired101 as study


def paths(a, b, target, i=0, j=0):
    if i == len(a) and j == len(b):
        yield 0, 0
    if i < len(a):
        for cost, mask in paths(a,b,target,i+1,j):
            yield cost+1, mask
    if j < len(b):
        for cost, mask in paths(a,b,target,i,j+1):
            yield cost+1, mask
    if i < len(a) and j < len(b):
        same = a[i] == b[j]
        for cost, mask in paths(a,b,target,i+1,j+1):
            yield cost+int(not same), mask | (target & (1 << i) if same else 0)


class Checks(unittest.TestCase):
    def test_every_short_path(self):
        texts = [x for n in range(4) for x in product("xy", repeat=n)]
        for a, b in product(texts, repeat=2):
            for mask in range(1 << len(a)):
                options = list(paths(a,b,mask))
                distance = min(options)[0]
                best = [v for cost,v in options if cost == distance]
                hits = [v.bit_count() for v in best]
                common, possible = mask, 0
                for v in best:
                    possible |= v
                    common &= v
                truth = study.Paths(distance, min(hits), max(hits), common, possible)
                self.assertEqual(study.optimal(a,b,mask), truth)
        for invalid in (-1, 2, False, .8):
            with self.assertRaises(ValueError):
                study.optimal("x", "", invalid)

    def test_total_and_position_disagree(self):
        ref = study.metrics._parse("ক্ষক্ষ")
        units = study.gcer.seg(ref.norm)
        self.assertEqual(units, ["ক্ষ"]*2)
        self.assertEqual(study.gcer.conj_class(units[0]), "other-2c")
        def result(t):
            return study.measure(ref, t, set(ref.raw), units, 3)
        left, right = result(ref.raw), result("ক্ষ")
        self.assertEqual(right[2], study.Paths(1,1,1,0,3))
        changes = study.events(left, right, 3)
        self.assertEqual((changes["upper"], changes["lower"]), (-1,-1))
        self.assertEqual(changes["guaranteed_lost"], 0)
        self.assertEqual(changes["lost"], 1)
        blank = study.events(left, result(""), 3)
        self.assertEqual(blank["guaranteed_lost"], 2)
        self.assertEqual(blank["exact_lost"], 1)

    def test_different_optimal_totals(self):
        self.assertEqual(study.optimal("ab","ba",3), study.Paths(2,0,1,0,3))
        self.assertEqual(study.optimal("ab","ab",2), study.Paths(0,1,1,2,2))

    def test_assignment(self):
        for a,b,key in ((None,None,"neither"), (0,None,"lost"), (None,0,"gained"),
                        (1,0,"reassigned"), (0,0,"same")):
            self.assertEqual(study.category(a,b), key)
        old = dict(box_r=[5,6,45,18], bucket=512, natural=160)
        new = dict(box_r=[5,7,45,17], bucket=512, natural=192)
        self.assertEqual(list(study.scopes("same",old,new,False)),
                         ["all","same","same/complement","same/height/lower",
                          "same/natural/higher","same/bucket/equal"])
        self.assertEqual(list(study.scopes("lost",old,None,True)), ["all","lost","strict"])


if __name__ == "__main__":
    unittest.main()
