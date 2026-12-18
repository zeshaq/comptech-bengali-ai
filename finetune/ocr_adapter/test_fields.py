"""No OCR weights needed for the training-only generated fields."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, features

import fields


class Fields(unittest.TestCase):
    def test_balanced_assignments_in_the_real_control_order(self):
        rows = [dict(condition=fields.KINDS[i % 4]) for i in range(512)]
        specs = fields.assignments(rows)
        self.assertEqual(specs, fields.assignments(rows))
        self.assertEqual(len(specs), 256)
        for kind in fields.KINDS:
            counts = Counter(item[1:4] for i, item in specs.items() if rows[i]["condition"] == kind)
            self.assertEqual(len(counts), 32)
            self.assertEqual(set(counts.values()), {2})
        self.assertEqual(sum(x[0].startswith("০") and len(x[0]) > 1 for x in specs.values()), 64)
        with self.assertRaisesRegex(ValueError, "128"):
            fields.assignments(rows[:-1])

    def test_refuses_other_training_revision(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "manifest.jsonl").write_text("{}")
            with self.assertRaisesRegex(ValueError, "training controls"):
                fields.prepare(home, home / "out")
            with patch.object(fields, "PAPER", fields.digest(home / "manifest.jsonl")):
                with patch.dict(fields.FONTS, {"NotoSerifBengali-Regular.ttf": "altered"}):
                    with self.assertRaisesRegex(ValueError, "font"):
                        fields.prepare(home, home / "out")

    @unittest.skipUnless(features.check("raqm"), "requires RAQM")
    def test_render_preserves_canvas_and_input(self):
        img = Image.new("L", (420, 85), 240)
        for face in fields.FONTS:
            for value in ("খাতা ০", "০১৪৮", "সময়"):
                out = fields.overlay(img, value, face, 32, 112, 1)
                self.assertEqual(out.size, img.size)
                self.assertLess(out.getextrema()[0], 240)
        self.assertEqual(img.getextrema(), (240, 240))
        with self.assertRaisesRegex(ValueError, "clipped"):
            fields.overlay(Image.new("L", (20, 20)), "খাতা ০", face, 32, 112, 0)


if __name__ == "__main__":
    unittest.main()
