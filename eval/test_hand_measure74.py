"""Independent invented boxes only. No models or staged inputs."""
from copy import deepcopy
from fractions import Fraction
from itertools import product
import json
from random import Random
import unittest

if __package__:
    from . import hand_measure74 as m, pilot_geometry
else:
    import hand_measure74 as m
    import pilot_geometry


def record(boxes, width=100, height=768, group=0):
    return dict(boxes=boxes, width=width, height=height, folder_group=group)


def polygon(rect):
    a, b, x, y = rect
    return ((a, b), (x, b), (x, y), (a, y))


def oracle(gold, predicted, threshold):
    """Brute force over all partial injections. IoU via tiny sets of unit pixels."""
    def pixels(box):
        x, y, u, v = box
        return set(product(range(x, u), range(y, v)))

    left, right = list(map(pixels, gold)), list(map(pixels, predicted))
    quality = {(j, i): Fraction(len(a & b), len(a | b))
               for j, b in enumerate(right) for i, a in enumerate(left)}
    best = (0, Fraction(0), ())
    for targets in product(range(-1, len(gold)), repeat=len(predicted)):
        pairs = tuple((j, i) for j, i in enumerate(targets) if i >= 0)
        if len({i for _, i in pairs}) == len(pairs) and all(quality[p]*100 >= threshold for p in pairs):
            best = min(best, (-len(pairs), -sum(quality[p] for p in pairs), pairs))
    return best[2], -best[1]


class Geometry(unittest.TestCase):
    def test_both_exact_thresholds_and_precision(self):
        w = 2**70
        ref = [0, 0, w, 1]
        for threshold, n in ((50, w//2), (75, 3*w//4)):
            # A unit difference cannot be represented as a float at these scales.
            for adjustment in (-1, 0, 1):
                self.assertEqual(m.match([ref], [[0, 0, n+adjustment, 1]], w, 1, threshold),
                                 () if adjustment < 0 else ((0, 0),))
            out = [[0, 0, w-1, 1], ref, ref]
            self.assertEqual(m.match([ref], out, w, 1, threshold), ((1, 0),))
            self.assertEqual(m.match([ref, ref], [ref, ref, ref], w, 1, threshold), ((0, 0), (1, 1)))

    def test_cardinality_displaces_perfect_pair_and_reoptimizes(self):
        a, b, c = [[x, 0, x+6, 2] for x in (0, 2, 4)]
        gold, predicted = [b, c], [b, a]
        self.assertEqual(m.match(gold, predicted, 10, 2), ((0, 1), (1, 0)))
        self.assertEqual(m.match(gold, predicted, 10, 2, 75), ((0, 0),))
        result = m.measure([record(gold, 10, 2)], [predicted])
        lo, hi = result["iou50"], result["iou75"]
        self.assertEqual([lo[k] for k in ("tp", "complete_pages", "ordered_pages", "inversions", "mean_iou")],
                         [2, 1, 0, 1, .5])
        self.assertEqual([hi[k] for k in ("tp", "fp", "fn", "complete_pages", "inversions", "f1", "mean_iou")],
                         [1, 1, 1, 0, 0, .5, 1.])

    def test_small_dense_graphs_against_pixel_oracle(self):
        rng = Random(741)
        def sample():
            return [rng.randrange(5), rng.randrange(4), rng.randrange(9, 13), rng.randrange(8, 11)]
        for _ in range(200):
            gold = [sample() for _ in range(rng.randrange(5))]
            predicted = [sample() for _ in range(rng.randrange(5))]
            if predicted and rng.randrange(2):
                predicted[-1] = predicted[0]
            broad = pilot_geometry.match(list(map(polygon, gold)), list(map(polygon, predicted)), 12, 10)
            self.assertEqual(m.match(gold, predicted, 12, 10), broad)
            if gold and len(set(map(tuple, gold))) == len(gold):
                report = m.measure([record(gold, 12, 10)], [predicted])
            else:
                report = None
            for cutoff in (50, 75):
                pairs, quality = oracle(gold, predicted, cutoff)
                self.assertEqual(m.match(gold, predicted, 12, 10, cutoff), pairs)
                if report:
                    stats = report[f"iou{cutoff}"]
                    self.assertEqual(stats["tp"], len(pairs))
                    self.assertAlmostEqual(stats["iou_sum"], float(quality))

    def test_empty_predictions_and_denominators(self):
        ref = [10, 2, 20, 8]
        for a, b in (([], []), ([ref], []), ([], [ref])):
            self.assertEqual(m.match(a, b, 100, 768), ())
        result = m.measure([record([ref])], [[]])
        self.assertEqual(result["iou50"], result["iou75"])
        r = result["iou50"]
        self.assertEqual([r[k] for k in ("tp", "fn", "fp", "f1", "recall", "precision", "mean_iou")],
                         [0, 1, 0, 0., 0., None, None])
        self.assertIsNone(r["breakdown"]["landscape"]["f1"])
        self.assertIsNone(r["breakdown"]["close"]["recall"])
        self.assertEqual(r["breakdown"]["interior"]["recall"], 0)
        self.assertNotIn("fp", r["breakdown"]["interior"])
        json.dumps(result, allow_nan=False)

    def test_slices_counts_order_and_duplicate_predictions(self):
        a, b, c = [0, 0, 80, 10], [5, 15, 90, 25], [20, 31, 100, 41]
        d, e, f = [1, 1, 51, 11], [0, 0, 20, 20], [1, 6, 70, 16]
        refs = [record([a,b,c]), record([d], 100, 60, 126), record([e], 20, 20), record([f])]
        proposed = [[c,a], [d,d], [], [f]]
        saved = deepcopy((refs, proposed))
        result = m.measure(refs, proposed)
        self.assertEqual((refs, proposed), saved)
        self.assertEqual(m.measure(refs[::-1], proposed[::-1]), result)
        public = json.dumps(result, allow_nan=False)
        self.assertNotIn("folder_group", public)
        self.assertNotIn("boxes", public)
        r = result["iou50"]
        self.assertEqual(r, result["iou75"])
        self.assertEqual([r[k] for k in ("pages", "references", "predictions", "tp", "fp", "fn",
                                         "complete_pages", "ordered_pages", "order_pairs", "inversions")],
                         [4, 6, 5, 4, 1, 2, 1, 1, 1, 1])
        self.assertEqual((r["f1"], r["precision"], r["recall"], r["mean_iou"]), (8/11, 4/5, 4/6, 1))
        parts = r["breakdown"]
        for key, n, hits in (("close", 2, 1), ("isolated", 4, 3), ("edge", 3, 2), ("interior", 3, 2)):
            self.assertEqual(parts[key], dict(references=n, tp=hits, fn=n-hits, recall=hits/n,
                                              iou_sum=hits, mean_iou=1))
        self.assertEqual((parts["portrait"]["pages"], parts["portrait"]["fn"]), (3, 2))
        self.assertEqual((parts["landscape"]["pages"], parts["landscape"]["fp"]), (1, 1))

    def test_centers_projected_with_strict_cutoff_and_original_order(self):
        # A and C are horizontal neighbors with equal vertical centers. B's center
        # is exactly 16 projected pixels away. Annotations have nonmonotonic y.
        a, b, c = [0, 7, 40, 9], [10, 39, 40, 41], [50, 7, 92, 9]
        for shift, close in ((0, 2), (-1, 3), (1, 2)):
            gold = [a, [b[0], b[1]+shift, b[2], b[3]+shift], c]
            r = m.measure([record(gold, height=1536)], [gold])["iou50"]
            self.assertEqual(r["breakdown"]["close"]["references"], close)
            self.assertEqual((r["ordered_pages"], r["inversions"], r["order_pairs"]), (1, 0, 3))
            self.assertEqual(m.measure([record(gold, height=1536)], [gold[::-1]])["iou50"]["inversions"], 3)

    def test_validation_even_on_unmatched_regions(self):
        rect = [0, 0, 20, 10]
        valid = record([rect])
        for invalid in (None, [0, 0, 1], [0, 0, 1., 7], [-1, 0, 8, 7], [0, 0, True, 1],
                        [1, 2, 0, 4], [0, 1, 1, 1], [0, 0, 101, 1], [0, 0, 1, 769]):
            with self.assertRaises(ValueError):
                m.match([], [invalid], 100, 768)
            with self.assertRaises(ValueError):
                m.measure([valid], [[rect, invalid]])
        for bad in (None, 0, .5, 50., 74, True, "75"):
            with self.assertRaises(ValueError):
                m.match([], [], 100, 768, bad)
        for edit in (dict(width=0), dict(height=True), dict(folder_group=-1), dict(folder_group=127),
                     dict(folder_group=False), dict(boxes=[]), dict(boxes=[rect, rect]), dict(id="extra")):
            with self.assertRaises(ValueError):
                m.measure([dict(valid, **edit)], [[]])
        for refs, boxes in (([], []), ([valid], []), ([valid], [None]), ([valid], [[], []]), ([{}], [[]])):
            with self.assertRaises(ValueError):
                m.measure(refs, boxes)
