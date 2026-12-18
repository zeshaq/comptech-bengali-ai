"""Synthetic coverage for training inventory and writer/phrase separation."""
from copy import deepcopy
from io import BytesIO
from pathlib import Path
import tempfile
import unittest

from PIL import Image

import inventory as inv


def example(n, name, ref):
    return dict(id="item-" + str(n), img=str(n)+".jpg", image_sha256=inv.digest(str(n).encode()),
                writer="bn_" + str(name), ref=ref)


class InventoryTests(unittest.TestCase):
    def test_reject_duplicate_and_noncanonical_training_records(self):
        rows = [example(1, 1, "ক"), example(2, 2, "খ")]
        inv.validate(rows)
        for update in (dict(img="../a.jpg"), dict(writer="bn_01"), dict(ref=""), dict(ref="a\nb"),
                       dict(ref="e\u0301"), dict(id=rows[0]["id"]), dict(image_sha256=rows[0]["image_sha256"])):
            with self.assertRaises(ValueError):
                inv.validate([rows[0], dict(rows[1], **update)])

    def test_reject_stale_and_duplicate_pixels(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = BytesIO()
            Image.new("RGB", (52, 32), "white").save(data, "JPEG")
            rows = [example(i, i, "a") for i in range(2)]
            for i, row in enumerate(rows):
                raw = data.getvalue()+b" "*i
                (root/row["img"]).write_bytes(raw)
                row["image_sha256"] = inv.digest(raw)
            with self.assertRaisesRegex(ValueError, "Duplicate gray"):
                list(inv.images(root, rows))
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                list(inv.images(root, [dict(rows[0], image_sha256="z")]))

    def test_strict_subset_and_unknown_character(self):
        pair = [example(1, 1, "a"), example(2, 2, "b")]
        idx = inv.partition(pair, writers=1)["blind"][0]
        held, fit = idx+1, 2-idx
        rows = [example(0, fit, "a b c d e f")]
        rows.extend(example(i+1, held, s) for i, s in enumerate(
                    ("a b c d e f", "c। d", "x a b c d e", "a b c d x", "!!", "ও")))
        split = inv.partition(rows, writers=1)
        self.assertEqual(split, dict(fit=[0], blind=[1,2,3,4,5,6], strict=[4,6]))
        self.assertEqual(inv.vocabulary(rows, split["fit"])["characters"], " abcdef")
        edited = deepcopy(rows)
        edited[1]["ref"] = "নতুন"
        self.assertEqual(inv.partition(edited, writers=1)["blind"], split["blind"])

    def test_natural_width_bucket_and_margin(self):
        self.assertEqual(inv.width(504, 48), (504, 768))
        self.assertEqual(inv.width(496, 48), (496, 512))
        self.assertEqual(inv.width(497, 48), (497, 768))
        self.assertEqual(inv.width(3040, 96), (1520, 1536))
        with self.assertRaises(ValueError):
            inv.width(1521, 48)

    def test_ctc_repeats_and_bucket_frames(self):
        self.assertEqual(inv.minimum("aaabb"), 8)
        self.assertEqual(inv.minimum(["ক্ষ", "ক্ষ", "ক"]), 4)
        analysis = inv.analyze(["aaabb", "aabc"], dict(fit=[0], blind=[1], strict=[1]),
                               [28, 32], [512, 512])
        self.assertEqual(analysis["caps"][1280]["short"], 1)
        self.assertEqual(analysis["unknown"]["blind"]["tokens"], 1)
        self.assertEqual(analysis["split"]["fit"]["bucket_slack"]["0"], 120)


if __name__ == "__main__":
    unittest.main()
