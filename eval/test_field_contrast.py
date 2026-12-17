from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import ImageChops, features

import field_contrast as fields


def response(raw, tokens=2):
    return dict(raw_hyp=raw, hyp=raw.strip(), truncated=False, tokens=tokens)


class Contrast(unittest.TestCase):
    def test_paired_empty_and_script(self):
        labels = [("frame", "৭", mode) for mode in fields.MODES]
        rows = [response("", 1), response("৭"), response(" "), response("7")]
        data = fields.compare(labels, rows)
        self.assertEqual(data["modes"]["blank"]["eos_only"], 1)
        self.assertEqual(data["modes"]["small"]["digit_changes"], 1)
        self.assertEqual(data["modes"]["small"]["digit_value_changes"], 0)
        self.assertEqual(data["paired"]["normal_exact_and_blank_rejected"], 1)
        self.assertEqual(data["paired"]["faint_lost_to_empty"], 1)
        self.assertEqual(data["paired"]["small_lost_to_empty"], 0)
        self.assertEqual(data["paired"]["small_lost_exact"], 1)
        self.assertEqual(data["paired"]["all_four_correct"], 0)
        self.assertEqual(data["background_failures"]["frame"]["faint"], 1)
        with self.assertRaises(ValueError):
            fields.compare(labels[:3], rows[:3])
        with self.assertRaises(ValueError):
            fields.compare(labels + labels, rows + rows)

    def test_blank_failure(self):
        labels = [("grid", "রং", mode) for mode in fields.MODES]
        data = fields.compare(labels, [response("রং")] * 4)
        self.assertEqual(data["background_failures"]["grid"]["blank"], 1)
        self.assertEqual(data["modes"]["blank"]["alphanumeric"], 1)
        self.assertEqual(data["paired"]["normal_exact_and_blank_rejected"], 0)
        self.assertEqual(data["paired"]["all_four_correct"], 0)

    @unittest.skipUnless(fields.FONT.exists() and features.check("raqm"), "needs Noto and RAQM")
    def test_controlled_variants_and_blinding(self):
        image = fields.Image.new("L", (384, 110), 249)
        blank, normal, faint, small = [
            fields.render(image, "দাগ ৬", mode, fields.FONT) for mode in fields.MODES
        ]
        self.assertIsNone(ImageChops.difference(image, blank).getbbox())
        self.assertLess(min(normal.getdata()), min(faint.getdata()))
        self.assertLess(sum(ImageChops.difference(image, small).getdata()),
                        sum(ImageChops.difference(image, normal).getdata()))
        cases = fields.build()
        self.assertEqual(len(cases), 192)
        self.assertEqual(len({key for _, _, key in cases}), 192)
        with TemporaryDirectory() as root:
            folder = Path(root) / "out"
            fields.write(folder, cases)
            manifest = (folder / "manifest.jsonl").read_text()
            for line in manifest.splitlines():
                row = json.loads(line)
                self.assertEqual(set(row), {"id", "img", "image_sha256"})
                raw = (folder / row["img"]).read_bytes()
                self.assertEqual(sha256(raw).hexdigest(), row["id"])
                self.assertEqual(row["img"], row["image_sha256"] + ".png")


if __name__ == "__main__":
    unittest.main()
