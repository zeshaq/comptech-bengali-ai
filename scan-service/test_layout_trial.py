"""Distinct source identities and order checks independent of recognized text."""
import unittest

from eval.layout_trial import coverage, page, segment_v5


def box(x0, x1):
    return dict(poly=[[x0, 0], [x1, 0], [x1, 10], [x0, 10]])


class CoverageTests(unittest.TestCase):
    regions = [{"text": "২৪০", "box": [x, 1, x + 5, 9]} for x in (1, 11, 21)]

    def test_equal_totals_can_hide_duplicate_and_miss(self):
        counts = coverage([box(0, 10), box(0, 10), box(20, 30)], self.regions)
        self.assertEqual(counts["crops"], counts["regions"])
        self.assertEqual(counts["missed"], 1)
        self.assertEqual(counts["duplicate_hits"], 1)
        self.assertEqual(counts["single"], 1)

    def test_combined_and_unmatched(self):
        counts = coverage([box(0, 20), box(30, 40), box(20, 30)], self.regions)
        self.assertEqual(counts["combined"], 1)
        self.assertEqual(counts["unmatched"], 1)
        self.assertEqual(counts["single"], 1)
        self.assertEqual(counts["missed"], 0)

    def test_order_of_repeated_values(self):
        counts = coverage([box(20, 30), box(0, 10), box(10, 20)], self.regions)
        self.assertEqual(counts["single"], 3)
        self.assertEqual(counts["inversions"], 2)

    def test_grid_repeated_values_and_merged_cells(self):
        image, regions = page("grid", "NotoSansBengali")
        self.assertEqual(len(regions), 30)
        self.assertEqual(sum(r["text"] == "বিশেষ শাখা" for r in regions), 2)
        self.assertEqual(len({r["box"] for r in regions}), 30)
        lines = segment_v5.segment_lines_v5(image)["lines"]
        counts = coverage(lines, regions)
        self.assertEqual(counts["single"], 30)
        self.assertEqual(counts["tagged"], 30)
        self.assertEqual(counts["inversions"], 0)
        self.assertEqual([line["cell"] for line in lines], sorted(line["cell"] for line in lines))


if __name__ == "__main__":
    unittest.main()
