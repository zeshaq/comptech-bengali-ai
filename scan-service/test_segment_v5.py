"""Offline table regressions. Grid tests need Noto Sans Bengali and Pillow with RAQM."""
import unittest

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

from app.segment_v5 import _table_rules, crops_v5, segment_lines_v5


def grid(font, border=False, multiline=False):
    page = Image.new("L", (1000, 900), 255)
    draw = ImageDraw.Draw(page)
    if border:
        draw.rectangle((0, 0, 999, 899), outline=0, width=28)
    words = []
    for row in range(8):
        for col, word in enumerate(("শিক্ষা", "বিদ্যালয়", "কাগজ", "১২৩৪")):
            x, y = 60 + 220 * col, 70 + 95 * row
            draw.rectangle((x, y, x + 220, y + 95), outline=0, width=2)
            offsets = (8, 50) if multiline and row == col == 0 else (26,)
            for dy in offsets:
                pos = (x + 28, y + dy)
                draw.text(pos, word, font=font, fill=0)
                words.append(draw.textbbox(pos, word, font=font))
    return cv2.cvtColor(np.asarray(page), cv2.COLOR_GRAY2BGR), words


class TableTests(unittest.TestCase):
    def test_short_separator_and_detached_stroke(self):
        ink = np.zeros((500, 1000), np.uint8)
        ink[50:450, 100] = 255
        ink[200, 100:220] = 255
        ink[200, 400:520] = 255
        mask, _, _ = _table_rules(ink, 20)
        self.assertTrue(mask[200, 160])
        self.assertFalse(mask[200, 460])

    def check_grid(self, **options):
        if not features.check("raqm"):
            self.skipTest("Pillow needs RAQM for Bangla shaping")
        try:
            font = ImageFont.truetype("NotoSansBengali-Regular.ttf", 35)
        except OSError:
            self.skipTest("Install Noto Sans Bengali to run grid tests")
        page, words = grid(font, **options)
        result = segment_lines_v5(page)
        lines = result["lines"]
        self.assertEqual(len(lines), len(words))
        centres = [((l + r) / 2, (t + b) / 2) for l, t, r, b in words]
        matched = []
        for line, crop in zip(lines, crops_v5(page, result), strict=True):
            self.assertIn("cell", line)
            poly = np.asarray(line["poly"], np.float32)
            hits = [i for i, pt in enumerate(centres) if cv2.pointPolygonTest(poly, pt, False) >= 0]
            self.assertEqual(len(hits), 1)
            matched.extend(hits)
            # Check that rule removal preserved the actual word, including its matra.
            x, y, _, _ = line["box_r"]
            l, t, r, b = words[hits[0]]
            np.testing.assert_array_equal(crop[t-y:b-y, l-x:r-x], page[t:b, l:r])
        self.assertCountEqual(matched, range(len(words)))

    def test_grid(self):
        self.check_grid()

    def test_grid_with_dark_border(self):
        self.check_grid(border=True)

    def test_two_lines_in_one_cell(self):
        self.check_grid(multiline=True)


if __name__ == "__main__":
    unittest.main()
