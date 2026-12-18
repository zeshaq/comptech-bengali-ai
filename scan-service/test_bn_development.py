"""Small invented cases for the offline BN development protocol. No dataset access."""
from copy import deepcopy
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "eval"))
import bn_development as dev


def fixture(complete=True):
    refs = [
        dict(ref="ঘর ০১", pool="neither", strict=True, quad=dev.quad([0, 0, 100, 10])),
        dict(ref="বই দুই", pool="small", strict=False, quad=dev.quad([0, 20, 100, 30])),
    ]
    observed = {i: dict(hyp=r["ref"], truncated=False) for i, r in enumerate(refs)}
    observed.update({2: dict(hyp="ঘর 01", truncated=False), 3: dict(hyp="ফুল", truncated=False)})
    a, b = [dict(id=i, quad=r["quad"]) for i, r in enumerate(refs)]
    routes = dict(jpeg=[a, b], source=[a, b], v3=[a], v5=[a, b],
                  context=[dict(id=2, quad=dev.quad([0, 0, 100, 22])), b])
    if not complete:
        refs.insert(1, dict(quad=dev.quad([0, 11, 70, 18])))
    matched = {k: dev.match(v, refs) for k, v in routes.items()}
    page = dict(writer="A" if complete else "B", complete=complete, truth=refs, routes=routes, matches=matched)
    return page, observed


class DevelopmentGeometry(unittest.TestCase):
    def test_ordinal_order_and_clipping(self):
        text = "0 0.5 0.25 0.5 0.25\n0 0.5 0.75 0.5 0.25"
        self.assertEqual(dev.annotations(text, 200, 80), [[50, 10, 150, 30], [50, 50, 150, 70]])
        for row in ("0 0.95 0.5 0.6 0.1", "0 0.5 0.75 0.5 0.25"):
            with self.assertRaises(ValueError):
                dev.annotations(text + "\n" + row, 200, 80)

    def test_split_cross_line_windows_at_holes(self):
        spans = list(dev.consecutive({i: dict(ref=str(i)) for i in [8, 2, 4, 1, 5]}))
        self.assertEqual([list(s) for s in spans], [[1, 2], [4, 5], [8]])

    def test_inverse_affine_maps_pixel_edges(self):
        self.assertEqual(dev.quad([1, 2, 8, 4], [[0, -1, 9], [1, 0, 0]]),
                         [[8, 1], [8, 8], [6, 8], [6, 1]])

    def test_context_does_not_share_more_pixels(self):
        def overlap(boxes, i, j):
            x, y, u, v = boxes[i]
            a, b, c, d = boxes[j]
            return max(0, min(u, c) - max(a, x)) * max(0, min(v, d) - max(y, b))

        rng = random.Random(21)
        for _ in range(80):
            boxes = []
            for _ in range(11):
                x, y = rng.randrange(50), rng.randrange(80)
                boxes.append([x, y, x+rng.randint(1, 25), y+rng.randint(8, 35)])
            expanded = dev.context(boxes, 120)
            for i, ((x, y, u, v), (a, b, c, d)) in enumerate(zip(boxes, expanded)):
                self.assertEqual((a, c), (x, u))
                self.assertTrue(0 <= b <= y < v <= d <= 120)
                self.assertLessEqual(max(y-b, d-v), (v-y)//8)
                for j in range(i):
                    self.assertEqual(overlap(boxes, i, j), overlap(expanded, i, j))

    def test_vertical_expansion_shares_gap_when_separated(self):
        boxes = [[0, 1, 80, 41], [20, 46, 40, 70], [100, 48, 120, 72]]
        self.assertEqual(dev.context(boxes, 73), [[0, 0, 80, 43], [20, 44, 40, 73], [100, 45, 120, 73]])

    def test_text_free_assignment_and_threshold(self):
        refs = [dict(quad=dev.quad([0, 0, 10, 10])), dict(quad=dev.quad([10, 0, 20, 10]))]
        bridge = dict(quad=dev.quad([0, 0, 20, 10]))
        self.assertEqual(dev.match([bridge, refs[0]], refs), [(0, 1), (1, 0)])
        self.assertEqual(dev.match([refs[1], refs[1]], refs), [(0, 1)])
        self.assertEqual(dev.match([], refs), [])

    def test_invalid_storage_rejected_before_inputs(self):
        with TemporaryDirectory() as root:
            target = Path(root) / "existing"
            target.mkdir()
            with self.assertRaises(ValueError):
                dev.prepare(*(Path(root) / "absent" for _ in range(4)), target)


class DevelopmentScore(unittest.TestCase):
    def test_unknown_box_excluded_only_from_joined_pages(self):
        good, readings = fixture()
        incomplete, _ = fixture(False)
        with self.assertRaises(ValueError):
            dev.joined(incomplete, "source", readings)
        report = dev.compare([good, incomplete], readings)
        self.assertEqual(report["pages"]["v5"]["items"], 1)
        self.assertEqual(report["lines"]["v5"]["all"]["items"], 4)
        self.assertEqual(report["lines"]["v5"]["strict"]["items"], 2)
        self.assertEqual(report["lines"]["v3"]["all"]["unlocated"], 2)
        self.assertEqual(report["lines"]["v5"]["all"]["unlocated"], 0)

    def test_fixed_assignment_separates_text_and_geometry(self):
        page, readings = fixture()
        report = dev.compare([page], readings)
        direct, fixed = (report["lines"][key]["all"] for key in ("context", "fixed"))
        self.assertEqual((direct["unlocated"], fixed["unlocated"]), (1, 0))
        self.assertEqual((direct["values_changed"], fixed["values_changed"]), (1, 0))
        self.assertEqual(fixed["digit_changed"], 1)
        self.assertEqual(report["changes"]["fixed minus v5"]["expanded_only"]["worse"], 1)
        self.assertEqual(dev.geometry([page])["context"]["lost"], 1)

    def test_capped_answer_keeps_edits_but_cannot_be_completed(self):
        page, readings = fixture()
        original = dev.joined(page, "source", readings)
        readings[0]["truncated"] = True
        capped = dev.joined(page, "source", readings)
        self.assertEqual(capped["capped_crops"], 1)
        self.assertEqual((original["exact_complete"], capped["exact_complete"]), (1, 0))
        self.assertEqual(capped["g_err"], 0)
        readings[0]["hyp"] = ""
        empty = dev.joined(page, "source", readings)
        self.assertEqual(empty["empty_crops"], 1)
        self.assertGreater(empty["g_err"], 0)

    def test_empty_and_extra_routes_preserve_page_denominator(self):
        page, readings = fixture()
        before = dev.joined(page, "source", readings)
        other = deepcopy(page)
        other["routes"]["v3"] = []
        missing = dev.joined(other, "v3", readings)
        self.assertEqual(missing["g_err"], before["g_ref"])
        other["routes"]["v3"] = page["routes"]["v5"] + [dict(id=3)]
        after = dev.joined(other, "v3", readings)
        self.assertGreater(after["w_err"], 0)
        self.assertEqual(after["g_ref"], before["g_ref"])
        self.assertEqual(before["crops"], 2)
