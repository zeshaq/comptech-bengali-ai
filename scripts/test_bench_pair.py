import unittest

from bench_pair import measure_window, summarize, windows


class PairTests(unittest.TestCase):
    def test_makespan_not_sum_of_worker_rates(self):
        result = measure_window([dict(start=2, end=5, n=8), dict(start=3, end=6, n=8)])
        self.assertEqual(result, dict(seconds=4, n=16, overlap_seconds=2))
        with self.assertRaises(ValueError):
            measure_window([dict(start=2, end=3, n=8), dict(start=3, end=6, n=8)])

    def test_alternating_order_and_correctness(self):
        groups = list(windows(2))
        self.assertEqual([phase for i, phase in groups], ["base", "v1", "both", "both", "v1", "base"])
        sample = dict(start=0, end=1, n=1, outputs=["ক"])
        records = {m: {k: sample for k in groups if k[1] in ("both", m)} for m in ("base", "v1")}
        records["v1"][1, "both"] = dict(sample, outputs=["খ"])
        metrics = summarize(records, 2)
        self.assertEqual(metrics["changed_outputs"], {"base": 0, "v1": 1})
        self.assertEqual(metrics["speedup"], 2)
        self.assertEqual(metrics["windows"]["both"]["images_per_second"], 2)
