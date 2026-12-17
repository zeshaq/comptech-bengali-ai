"""Verify the challenge geometry without running either detector."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageChops

from eval import grid_challenge as fixture
from gcer import norm
from spotting import side
from spotting_pages import GRID, MIXED, PLAIN, TILTED


class GridChallengeTests(unittest.TestCase):
    def test_cell_and_word_identity(self):
        prior = {norm(t) for groups in (GRID, MIXED, PLAIN, TILTED) for group in groups for t in group}
        for kind, index in product(fixture.TABLES + fixture.CONTROLS, range(4)):
            image, page = fixture.render(kind, index)
            slots, order, occupied = [], [], []
            for item in page["cells"]:
                r, c = item["cell"]
                h, w = item["span"]
                slots.extend(product(range(r, r + h), range(c, c + w)))
                order.extend((item["cell"], p) for p in range(item["count"]))
            for line in page["lines"]:
                self.assertNotIn(norm(line["ref"]), prior)
                self.assertEqual(len(line["ref"].split()), len(line["words"]))
                if line["cell"] is not None:
                    occupied.append((line["cell"], line["part"]))
                    quad = next(s["quad"] for s in page["cells"] if s["cell"] == line["cell"])
                    self.assertTrue(all(side(quad[k-1], q, pt) > 0 for pt in line["quad"]
                                        for k, q in enumerate(quad)))
                if not page["angle"]:
                    for rect in line["words"]:
                        ink = image.crop((*rect[0], *rect[2]))
                        backdrop = Image.new("L", ink.size, image.getpixel((0, 0)))
                        self.assertEqual(ImageChops.difference(ink, backdrop).getbbox(), (0, 0, *ink.size))
            self.assertEqual(occupied, order)
            if page["table"]:
                rows, cols = page["shape"]
                self.assertCountEqual(slots, product(range(rows), range(cols)))
                matches = [line["cell"] for line in page["lines"] if line["cell"] is not None]
                values = [line["ref"] for line in page["lines"] if line["cell"] is not None]
                self.assertTrue(any(matches[i] != matches[j] and values[i] == values[j]
                                    for i in range(len(values)) for j in range(i)))

    def test_reproducible_private_export(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = fixture.prepare(root / "trial")
            self.assertEqual(first["pages"], 48)
            self.assertEqual(first, fixture.prepare(root / "repeat"))
            self.assertEqual((root / "trial/refs.json").stat().st_mode & 0o777, 0o600)
            with self.assertRaises(FileExistsError):
                fixture.prepare(root / "trial")


if __name__ == "__main__":
    unittest.main()
