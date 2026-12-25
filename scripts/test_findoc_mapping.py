import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from . import findoc_mapping


class Mapping(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory()))
        self.data = self.base / "input"
        self.images = self.data / "images/OCR_Data"
        self.images.mkdir(parents=True)
        self.out = self.base / "private"
        for i in range(1, 11):
            Image.new("RGB", (i + 20, 40)).save(self.images / f"FinDoc{i:03}.jpg")
        self.box = dict(original_width=22, original_height=40, type="rectanglelabels",
                        value=dict(x=4, y=4, width=80, height=20, rectanglelabels=["date"]))
        self.row = dict(file_upload="FinDoc_ (10).jpg", annotations=[dict(result=[self.box])])

    def run_rows(self, rows):
        (self.data / "BanglaFinDoc.json").write_text(json.dumps(rows))
        return findoc_mapping.audit(self.data, self.out)

    def test_lexical_rank_with_missing_records(self):
        receipt = self.run_rows([self.row])
        self.assertEqual(receipt["direct_matches"], 0)
        self.assertEqual(receipt["rank_matches"], 1)
        self.assertEqual(receipt["unassigned"], 9)
        self.assertEqual(receipt["review"], 1)
        self.assertEqual(receipt["verified"], 0)
        self.assertNotIn("FinDoc", (self.out / "mapping.jsonl").read_text())
        with self.assertRaises(FileExistsError):
            self.run_rows([self.row])

    def test_duplicate_annotation_fails(self):
        with self.assertRaises(ValueError):
            self.run_rows([self.row, self.row])

    def test_shared_dimensions_and_invalid_geometry(self):
        Image.new("RGB", (22, 40), "red").save(self.images / "FinDoc001.jpg")
        self.box["value"]["x"] = 99
        receipt = self.run_rows([self.row])
        self.assertEqual(receipt["shared_dimensions"], 1)
        self.assertEqual(receipt["invalid_boxes"], 1)
        self.assertEqual(receipt["review"], 0)
        self.assertEqual(receipt["quarantine"], 1)

    def test_prior_use_blocks_overlay(self):
        import hashlib
        prior = self.base / "prior.jsonl"
        prior.write_text(json.dumps(dict(image="FinDoc002.jpg")) + "\n")
        (self.data / "BanglaFinDoc.json").write_text(json.dumps([self.row]))
        key = hashlib.sha256(self.row["file_upload"].encode()).hexdigest()
        with self.assertRaises(ValueError):
            findoc_mapping.audit(self.data, self.out, [key], prior)
        result = findoc_mapping.audit(self.data, self.out, prior=prior)
        self.assertEqual(result["prior_records"], 1)
        self.assertEqual(result["review"], 0)
        self.assertEqual(result["quarantine"], 1)

    def test_review_uses_ranked_file_and_escapes_label(self):
        import hashlib
        self.box["value"]["rectanglelabels"] = ["<synthetic>"]
        (self.data / "BanglaFinDoc.json").write_text(json.dumps([self.row]))
        key = hashlib.sha256(self.row["file_upload"].encode()).hexdigest()
        with self.assertRaises(ValueError):
            findoc_mapping.audit(self.data, self.out, [key])
        prior = self.base / "prior.jsonl"
        prior.write_text(json.dumps(dict(image="FinDoc001.jpg")) + "\n")
        receipt = findoc_mapping.audit(self.data, self.out, [key], prior)
        page = (self.out / "review.html").read_text()
        self.assertIn("FinDoc002.jpg", page)
        self.assertIn("&lt;synthetic&gt;", page)
        self.assertEqual(receipt["verified"], 0)
