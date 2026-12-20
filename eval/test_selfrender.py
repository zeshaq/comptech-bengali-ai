"""Checks for the self-rendering probe on drawn examples, never on the panel."""
import unittest

from PIL import Image, ImageDraw

import selfrender as s


def crop(text, face="Sans", suffix="Bengali", size=28):
    image = Image.new("L", (400, 60), 255)
    ImageDraw.Draw(image).text((20, 40), text, font=s.font(face, suffix, "Regular", size), anchor="ls", fill=0)
    box = s.ImageOps.invert(image).getbbox()
    return s.ink(image, box)


class Probe(unittest.TestCase):
    def test_swaps_cover_the_other_script_and_the_shape_group(self):
        self.assertEqual(s.swaps("8"), ["৮", "৪", "B"])
        self.assertEqual(s.swaps("০"), ["0", "O"])
        self.assertEqual(s.swaps("-"), [])
        self.assertIn("4৪", s.neighbours("48"))

    def test_the_true_text_drawn_in_its_own_font_costs_almost_nothing(self):
        seen = crop("797-৪৩৫৮")
        # Trimming marks fainter than a quarter of the range leaves a trace.
        self.assertLess(s.cost(seen, "797-৪৩৫৮", s.base.FACES), 0.001)
        self.assertEqual(s.margin(seen, "797-৪৩৫৮", s.base.FACES), (0, "797-৪৩৫৮"))

    def test_a_wrong_script_is_repaired_with_the_same_font(self):
        change, text = s.margin(crop("৭৯৭-4358"), "৭৯৭-৪৩৫৮", s.base.FACES)
        self.assertGreater(change, 0)
        self.assertEqual(text, "৭৯৭-4358")

    def test_threshold_respects_the_allowed_cost(self):
        self.assertEqual(s.separate([0.5, 0.2], [0.3, 0.0, 0.0], 0), dict(caught=1, correct=0, threshold=0.3))
        self.assertEqual(s.separate([0.5, 0.2], [0.3, 0.0, 0.0], 1), dict(caught=2, correct=1, threshold=0.0))
        self.assertEqual(s.separate([0.1], [0.3], 0)["caught"], 0)


if __name__ == "__main__":
    unittest.main()
