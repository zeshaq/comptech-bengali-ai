"""Synthetic regressions for misplaced BN-HTRd page crops."""
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from bn_integrity import SHIFTED, eligible_rows, held_out, projected, verify, verify_writer


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)

    def test_shifted_scan_has_valid_name_and_wrong_pixels(self):
        folder = self.root / "200"
        (folder / "Lines").mkdir(parents=True)
        (folder / "Lines/200_1.txt").write_text("1 0.5 0.5 0.5 0.5\n")
        for i in (1, 2):
            source = np.random.default_rng(i).integers(0, 256, (121, 243, 3), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(folder / f"200_{i}.jpg"), source))
        path = folder / "Lines/200_1_1.jpg"
        rows = [("200_1", path, "train")]
        for page in (1, 2):
            source = cv2.imread(str(folder / f"200_{page}.jpg"))
            crop = projected(source, (0.5, 0.5, 0.5, 0.5))
            np.testing.assert_array_equal(crop, source[30:90, 60:182])
            self.assertTrue(cv2.imwrite(str(path), crop))
            self.assertEqual(verify_writer((folder, rows, True)), {("train", "200_1", f"200_{page}"): 1})
            if page == 1:
                self.assertEqual(verify_writer((folder, rows, False)), {("train", "200_1", "200_1"): 1})
            else:
                with self.assertRaisesRegex(ValueError, "byte match"):
                    verify_writer((folder, rows, False))

    def test_filter_includes_neither_shifted_lines_nor_their_derivatives(self):
        path = self.root / "manifest.jsonl"
        pages = ["200_1", *SHIFTED]
        for faint in (True, False):
            rows = [dict(page=p) if faint else dict(meta=dict(page=p),
                    image_info=[dict(image_url=f"images/lines/{p}_1.jpg")]) for p in pages]
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.assertEqual(list(eligible_rows(path, faint=faint)), [rows[0]])

    def test_split_and_path_drift(self):
        self.assertIn("121_2", held_out())
        with self.assertRaisesRegex(ValueError, "test page"):
            verify(self.root, [("121_2", Path("121_2_1.jpg"), "train")])
        path = self.root / "manifest.jsonl"
        for page, name in [("121_2", "121_2_1.jpg"), ("65_3", "65_1_1.jpg"),
                           ("65_3", "../65_3_1.jpg")]:
            path.write_text(json.dumps(dict(meta=dict(page=page),
                            image_info=[dict(image_url="images/lines/" + name)])))
            with self.assertRaises(ValueError):
                list(eligible_rows(path))
        path.write_text(json.dumps(dict(page="121_2")))
        with self.assertRaises(ValueError):
            list(eligible_rows(path, faint=True))


if __name__ == "__main__":
    unittest.main()
