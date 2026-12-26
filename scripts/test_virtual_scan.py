import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageDraw
from . import virtual_scan as scan


class Scanner(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.image = Image.new("L", (200, 160), 255)
        ImageDraw.Draw(self.image).rectangle((50,50,120,80), fill=0)
        self.pdf = self.root/"fixture.pdf"
        self.image.save(self.pdf, resolution=144)

    def test_pixel_geometry(self):
        points = [[50,50],[120,50],[120,80],[50,80]]
        out, review = scan.transform(points, (200,160), 90)
        self.assertFalse(review)
        self.assertAlmostEqual(out[0][0], 70)
        self.assertAlmostEqual(out[0][1], 130)
        self.assertTrue(scan.transform([[0,0],[10,0],[10,10],[0,10]], (200,160), 1)[1])

    def test_invalid_geometry(self):
        for polygon in ([[0,0]]*4, [[0,0],[2,2],[2,0],[0,2]], [[-1,0],[1,0],[1,1],[0,1]]):
            with self.assertRaises(ValueError):
                scan.transform(polygon, (200,160), 0)

    def test_reproducible_and_private(self):
        a = scan.build(self.pdf, self.root/"a", 1, 144, 7, [])
        b = scan.build(self.pdf, self.root/"b", 1, 144, 7, [])
        self.assertEqual(a, b)
        self.assertNotEqual(a["clean"], a["scan"])
        self.assertEqual(a["size"], [200,160])
        self.assertFalse(a["calibrated"])
        self.assertTrue(a["review"])
        self.assertEqual(json.loads((self.root/"a/receipt.json").read_text()), a)
        with self.assertRaises(FileExistsError):
            scan.build(self.pdf, self.root/"a", 1, 144, 7, [])

    def test_missing_page(self):
        with self.assertRaises(ValueError):
            scan.build(self.pdf, self.root/"bad", 2, 144, 7, [])
        self.assertFalse((self.root/"bad/receipt.json").exists())

    def test_clipped_annotation_and_invalid_receipt(self):
        quad = [[0,0],[200,0],[200,160],[0,160]]
        receipt=scan.build(self.pdf,self.root/"clipped",1,144,26,[quad])
        self.assertTrue(receipt["polygons"][0]["clipped"])
        self.assertTrue(receipt["polygons"][0]["review"])
        with self.assertRaises(ValueError):
            scan.build(self.pdf,self.root/"invalid",1,144,26,[[[0,0]]*4])
        self.assertFalse((self.root/"invalid/receipt.json").exists())
