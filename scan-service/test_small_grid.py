"""Hand-built array checks only. Never run a detector on the prospective fixtures here."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from eval import small_grid_trial as trial

grid = trial.small_grid


def quad(l, t, r, b):
    return [[l, t], [r, t], [r, b], [l, b]]


def toy():
    # Three rows and columns with a two-column header, two-row label, hole and wrapped cell.
    image = np.full((380, 560, 3), 255, np.uint8)
    page = dict(kind="toy", table=True, cells=[], lines=[])
    for r, c, h, w, count in [(0, 0, 1, 2, 1), (0, 2, 1, 1, 1), (1, 0, 2, 1, 1),
                              (1, 1, 1, 1, 0), (1, 2, 1, 1, 1), (2, 1, 1, 1, 1), (2, 2, 1, 1, 2)]:
        x, y = 40 + 160*c, 40 + 100*r
        u, d = x + 160*w, y + 100*h
        cv2.rectangle(image, (x, y), (u, d), (100, 100, 100))
        page["cells"].append(dict(cell=[r, c], span=[h, w], quad=quad(x, y, u, d), count=count))
        for part in range(count):
            a, b = (x + u)//2 - 30, (y + d)//2 - 10 + 20*(2*part - count + 1)
            words = [quad(a+i, b, a+i+24, b+20) for i in (0, 36)]
            for i in (0, 36):
                image[b:b+20, a+i:a+i+24] = 0
            page["lines"].append(dict(cell=[r, c], part=part, quad=quad(a, b, a+60, b+20),
                                      words=words, ref="০৭"))
    return page, image


class SmallGridTests(unittest.TestCase):
    def setUp(self):
        self.page, self.image = toy()
        self.fallback = dict(angle=0.0, lines=[])
        self.output = grid.choose(self.image, self.fallback)
        self.lines = self.output["lines"]
        self.crops = trial.layout.segment_v5.crops_v5(self.image, self.output)

    def stats(self, lines, images):
        return trial.geometry(self.page, self.image, dict(self.output, lines=lines), images)[0]

    def test_spans_blank_and_wrapped_identity(self):
        counts = self.stats(self.lines, self.crops)
        self.assertEqual((counts["structural"], counts["correct_id"], counts["words_matched"]), (1, 7, 14))
        self.assertEqual((self.lines[0]["span"], self.lines[2]["span"]), ([1, 2], [2, 1]))
        self.assertEqual([l["part"] for l in self.lines[-2:]], [0, 1])
        self.assertEqual((counts["empty_fills"], counts["pixel_errors"], counts["id_collisions"]), (0, 0, 0))

    def test_refuse_uncertain_pages_without_mutating_v5(self):
        tagged = dict(lines=[dict(cell=[0, 0])])
        self.assertIs(grid.choose(self.image, tagged), tagged)
        for edit, color in ((np.s_[40, 90:100], 255), (np.s_[40:341, 520], 255),
                            (np.s_[3:11, 18:90], 0), (np.s_[180:195, 360], 255),
                            (np.s_[141:166, 228:260], 0)):
            image = self.image.copy()
            image[edit] = color
            self.assertIs(grid.choose(image, self.fallback), self.fallback)
        self.assertIs(grid.choose(np.full_like(self.image, 255), self.fallback), self.fallback)
        self.assertEqual(self.fallback, dict(angle=0.0, lines=[]))
        with self.assertRaises(grid.Ambiguous):
            # An L-shaped opening cannot represent one rectangular spanning cell.
            list(grid.rectangles(np.array([[1, 1], [0, 1], [1, 1]]), np.array([[1, 0, 1], [1, 1, 1]])))

    def test_geometry_order_pixels_and_owner_fail_independently(self):
        self.assertGreater(self.stats(self.lines[::-1], self.crops[::-1])["inversions"], 0)
        duplicate = self.stats(self.lines * 2, self.crops * 2)
        self.assertEqual((duplicate["duplicates"], duplicate["id_collisions"]), (7, 7))
        bad = self.stats([dict(self.lines[0], span=[1, 1])] + self.lines[1:], self.crops)
        self.assertEqual((bad["geometric"], bad["structural"]), (1, 0))
        altered = self.stats(self.lines, [255 - self.crops[0]] + self.crops[1:])
        self.assertEqual((altered["pixel_errors"], altered["structural"]), (1, 0))
        l, t, r, b = self.lines[0]["box_r"]
        narrow = dict(self.lines[0], box_r=[l + 6, t, r, b], poly=quad(l + 6, t, r, b))
        cut = self.stats([narrow] + self.lines[1:], [self.image[t:b, l+6:r]] + self.crops[1:])
        self.assertEqual((cut["geometric"], cut["words_uncovered"], cut["structural"]), (1, 1, 0))
        self.assertTrue(trial.inside(quad(0, 0, 20, 20), quad(-.00001, 0, 20, 20)))
        self.assertFalse(trial.inside(quad(0, 0, 20, 20), quad(-.02, 0, 20, 20)))

    def test_equal_counts_hide_per_reference_regression(self):
        base = dict(lines=self.lines[1:])
        new = dict(lines=self.lines[:-1])
        pair = (self.page, self.image, base, self.crops[1:], new, self.crops[:-1])
        with patch.object(trial, "compare", return_value=[pair]):
            totals = trial.evaluate([])[0]["tables"]["paired"]
        self.assertEqual((totals["gained"], totals["lost"], totals["invalid"]), (1, 1, 1))

    def test_digits_script_and_cap(self):
        lines = [dict(line, id=i) for i, line in enumerate(self.lines)]
        samples = {i: dict(hyp=t, truncated=i == 2) for i, t in enumerate(["07", "৭"] + ["০৭"]*5)}
        result = trial.recognition([(self.page, lines)], samples)
        self.assertEqual((result["exact"], result["digits_exact"], result["digits_value"]), (4, 4, 5))
        self.assertEqual((result["caps"], result["exact_pages"]), (1, 0))

    def test_unrecognized_sources_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "refs.json").write_bytes(b"[]")
            with self.assertRaisesRegex(ValueError, "challenge"):
                list(trial.challenge(root))
            with self.assertRaisesRegex(ValueError, "geometry"):
                trial.stage(root, {"manifest.jsonl": b""}, False)


if __name__ == "__main__":
    unittest.main()
