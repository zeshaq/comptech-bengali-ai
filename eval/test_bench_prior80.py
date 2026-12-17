"""Check speed and order decision on invented times."""
import unittest
from eval import bench_prior80 as bench


class Speed(unittest.TestCase):
    def test_needs_both_order_strata_and_wins(self):
        pair=lambda n:dict(build=n,load=100)
        self.assertTrue(bench.decision([pair(120)]*12)["passed"])
        self.assertFalse(bench.decision([pair(119)]*12)["passed"])
        self.assertFalse(bench.decision([pair(300)]*9+[pair(100)]*3)["passed"])
        self.assertFalse(bench.decision([pair(300),pair(100)]*6)["passed"])
        d=bench.decision([pair(125),pair(135)]*6)
        self.assertEqual(d["first"],dict(build=1.25,load=1.35))
        self.assertEqual(d["median_ratio"],1.3)
        self.assertEqual(d["saved_ns"],30)
        self.assertTrue(d["passed"])

    def test_missing_pair_and_bad_counts(self):
        with self.assertRaises(ValueError):
            bench.decision([dict(build=1,load=1)]*11)
        for n in (0,True,float("nan")):
            with self.assertRaises(ValueError):
                bench.decision([dict(build=n,load=1)]*12)
