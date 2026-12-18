"""Synthetic aggregates for the study 70 CPU receipt checks."""
from copy import deepcopy
from statistics import median
import unittest

try:
    import crnn70_study as study
except ModuleNotFoundError as exc:
    if exc.name not in ("numpy", "regex"):
        raise
    study = None


@unittest.skipIf(study is None, "Requires NumPy and regex")
class Receipt(unittest.TestCase):
    def test_traffic(self):
        self.assertEqual(len(study.BATCHES), 24)
        self.assertEqual([n for w, i, n in study.BATCHES if n < 32], [18, 10, 2])
        self.assertEqual(len(study.SHAPES), 9)
        size = study.SIZES
        self.assertEqual(sum(w*n*48 for w, i, n in study.BATCHES), size["pageable_h2d"])
        self.assertEqual(sum(w*n*165 for w, i, n in study.BATCHES), size["pageable_d2h"])
        self.assertEqual(sum(w*n*165 for w, n, j in study.SHAPES), 27456000)
        self.assertEqual(2*32*1024*165, size["pinned_output"])

    def test_pairs(self):
        def row(k, t):
            return dict(arm=k, seconds=float(t), after=dict(peak_allocated=1, peak_reserved=8))

        a, b = [1, 9, 2, 2]*2, [1, 3, 1, 5]*2
        trials = [[row("a", x), row("b", y)][::(-1 if i % 2 else 1)]
                  for i, (x, y) in enumerate(zip(a, b, strict=True))]
        times = {k: dict(minimum=min(t), median=median(t), maximum=max(t)) for k, t in [("a", a), ("b", b)]}
        ratios = [1, 3, 2, .4]*2
        doc = dict(pairs=trials, warm=trials[0], arms=["a", "b"], ratios=ratios, seconds=times,
                   lines_per_second=dict(a=351, b=351), minimum=.4, maximum=3, median=1.5)
        out, rows = study.verify_phase(doc, ("a", "b"))
        self.assertEqual(len(rows), 18)
        self.assertEqual((out["ratio"], out["improved"]), (1.5, 4))
        for bad in ("order", "drop", "ratios", "negative"):
            change = deepcopy(doc)
            if bad == "order":
                change["pairs"][1].reverse()
            elif bad == "drop":
                change["pairs"].pop()
            elif bad == "ratios":
                change["ratios"][4] = 1.2
            else:
                change["pairs"][2][0]["seconds"] = -1.
            with self.assertRaises(ValueError):
                study.verify_phase(change, ("a", "b"))

    def test_memory(self):
        row = dict(allocated=1, reserved=3, peak_allocated=4, peak_reserved=5, process_peak_rss=12)
        study.memory(row)
        for k, v in (("reserved", 0), ("allocated", 4), ("peak_allocated", 6), ("process_peak_rss", True)):
            with self.assertRaises(ValueError):
                study.memory(dict(row, **{k: v}))
