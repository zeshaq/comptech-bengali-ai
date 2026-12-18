"""Synthetic cue arrays only. No page archive, ledger or models."""
import unittest

import numpy as np

if __package__:
    from .hand_projection74 import detect
else:
    from hand_projection74 import detect


class Projection74(unittest.TestCase):
    def setUp(self):
        self.cues = np.zeros((2, 768, 128), np.uint8)

    def test_blank_and_vertical_background(self):
        self.assertEqual(detect(self.cues, 2000, 1400), [])
        self.cues[0] = 255
        self.cues[1] = np.arange(128, dtype=np.uint8)
        self.cues[1, ::3] += 4
        self.assertEqual(detect(self.cues, 2000, 1400), [])

    def test_round_out_and_keep_edges(self):
        self.cues[1, :17, :92] = 255
        self.cues[1, 60:80, 5:92] = 255
        self.cues[1, 745:, 30:] = 255
        original = self.cues.copy()
        self.cues.flags.writeable = False
        # The triangular kernel adds three rows on each unbounded side
        # of a flat band at the 20% cutoff. Then add the per-band padding.
        grid = [[0, 0, 93, 22], [4, 54, 93, 86], [29, 739, 128, 768]]
        self.assertEqual(detect(self.cues, 128, 768), grid)
        for width, height in ((1117, 1603), (2951, 753), (87, 271)):
            with self.subTest(width=width, height=height):
                found = detect(self.cues, width, height)
                self.assertIs(type(found), list)
                self.assertEqual(len(found), len(grid))
                for box, bounds in zip(found, grid, strict=True):
                    self.assertIs(type(box), list)
                    self.assertTrue(all(type(v) is int for v in box))
                    for edge, cell, pixels, size, sign in zip(
                            box, bounds, (width, height)*2, (128, 768)*2, (1, 1, -1, -1), strict=True):
                        error = sign * (cell * pixels - edge * size)
                        self.assertTrue(0 <= error < size)
                self.assertEqual(detect(self.cues, width, height), found)
        np.testing.assert_array_equal(self.cues, original)

    def test_words_and_occurrences(self):
        for y in (90, 350, 560):
            self.cues[1, y:y+14, 7:28] = 84
            self.cues[1, y+2:y+17, 35:61] = 96
            self.cues[1, y-1:y+15, 91:115] = 75
        found = detect(self.cues, 128, 768)
        self.assertEqual(len(found), 3)
        for (l, t, r, b), y in zip(found, (90, 350, 560), strict=True):
            self.assertEqual((l, r), (6, 116))
            self.assertTrue(t <= y-1 < y+17 <= b)
        self.assertEqual(detect(self.cues, 1, 1), [[0, 0, 1, 1]])

    def test_valley_inside_nonblank_band(self):
        # A weak bridge keeps all rows occupied between the two peaks.
        self.cues[1, 200:248, 10:105] = 26
        self.cues[1, 200:218, 10:105] = 120
        self.cues[1, 230:248, 10:105] = 120
        first, second = detect(self.cues, 128, 768)
        self.assertTrue(first[1] <= 200 < 218 <= first[3] < 239)
        self.assertTrue(209 < second[1] <= 230 < 248 <= second[3])

    def test_isolated_flecks_and_thin_strokes(self):
        self.cues[1, 87, :] = 255
        self.cues[1, 180:210, 55:57] = 255
        self.cues[1, 500, 27] = 255
        self.assertEqual(detect(self.cues, 128, 768), [])

    def test_contract(self):
        for sample in (None, self.cues[0], self.cues[:, :-1], self.cues.astype(np.int16),
                       self.cues[:, :, ::-1], self.cues.transpose(0, 2, 1)):
            with self.assertRaises(ValueError):
                detect(sample, 128, 768)
        for width, height in ((0, 2), (1, -9), (1.0, 2), (True, 2), (1, np.int64(2))):
            with self.assertRaises(ValueError):
                detect(self.cues, width, height)


if __name__ == "__main__":
    unittest.main()
