from collections import Counter
from itertools import permutations
import unittest

try:
    import ensemble68_timing as timing
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "regex"}:
        raise
    timing = None


@unittest.skipIf(timing is None, "Requires NumPy and regex")
class Balanced(unittest.TestCase):
    def test_schedule(self):
        expected = Counter(dict.fromkeys(timing.search.ARMS, 3))
        self.assertEqual(len(timing.PLAN), 12)
        for position in zip(*timing.PLAN, strict=True):
            self.assertEqual(Counter(position), expected)
        neighbors = Counter(pair for order in timing.PLAN for pair in zip(order, order[1:]))
        self.assertEqual(neighbors, Counter(dict.fromkeys(permutations(timing.search.ARMS, 2), 3)))

    def test_paired_ratio(self):
        times = dict(scan1=[1, 9, 4]*4, bound1=[5, 2, 1]*4, scan4=[3]*12, bound4=[3]*12)
        result = timing.stats(times, 36)
        self.assertEqual(result["1"]["median"], 4)
        self.assertEqual(result["1"]["improved"], 8)
        self.assertEqual(result["4"]["improved"], 0)
        self.assertEqual(result["4"]["lines_per_s"], [12, 12])
        for bad in (0., -1., float("nan"), float("inf")):
            times["bound4"][0] = bad
            with self.assertRaises(ValueError):
                timing.stats(times, 36)
        times["bound4"].pop(0)
        with self.assertRaises(ValueError):
            timing.stats(times, 36)
