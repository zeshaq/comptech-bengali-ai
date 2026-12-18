import random
import unittest

import numpy as np

import line_training_data as data
from ink import Line


def line():
    image = np.full((32, 89), 230, np.uint8)
    for a, b in ((1, 8), (10, 16), (38, 53), (74, 84)):
        image[8:24, a:b] = 23
    return Line.observe(image)


class GeometryTest(unittest.TestCase):
    def test_scaled_features(self):
        x = line()
        self.assertEqual(list(data.geometry(x)), [(2/16, 7/16, 6/16, 1., 0.),
                                                   (22/16, 6/16, 15/16, 0., 0.),
                                                   (21/16, 15/16, 10/16, 0., 1.)])
        x.gaps[1] = (10, 38)
        with self.assertRaises(ValueError):
            list(data.geometry(x))

    def test_reduced_mask_and_boundaries(self):
        x = line()
        for view in ("middle", "uneven"):
            y = data.compress(x, [False, True, True], view, random.Random(0))
            self.assertIs(data.compress(x, [False]*3, view, None), x)
            np.testing.assert_array_equal(x.ink[:, x.ink.any(0)], y.ink[:, y.ink.any(0)])
            self.assertEqual(len(x.gaps), len(y.gaps))
            self.assertEqual(x.gaps[0], y.gaps[0])
            for a, b in zip(data.geometry(x), data.geometry(y), strict=True):
                self.assertEqual(a[1:], b[1:])
                self.assertGreaterEqual(a[0], b[0])
                self.assertGreater(b[0], 0)
            with self.assertRaises(ValueError):
                data.compress(x, [True]*2, view, random.Random(2))
        blank = Line.observe(np.full((8, 14), 230, np.uint8))
        self.assertEqual(list(data.geometry(blank)), [])

    def test_no_candidate_single_and_multiword_exposure(self):
        y = np.array([0, 0, 1, 1, 0], np.uint8)
        offsets = np.array([0, 0, 2, 4, 5, 5], np.int32)
        self.assertEqual(data.sequence_ids(offsets, y).tolist(), [1, 2, 3, 7, 12, 17])
        with self.assertRaises(ValueError):
            data.sequence_ids(np.array([0, 3, 2, 5]), y)
