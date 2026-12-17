"""In-memory synthetic checks. No model, earlier split or private file is required."""
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
import unicodedata

from PIL import Image, ImageChops

import receipt_pages as pages
import receipt_pages_text as text


class ReceiptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files, cls.meta = pages.assemble(dict(labels=set(), images=set()))
        cls.docs = list(map(json.loads, cls.files["receipts.jsonl"].splitlines()))
        refs = map(json.loads, cls.files["refs.jsonl"].splitlines())
        cls.refs = {row["id"]: row for row in refs}

    def test_balanced_design(self):
        self.assertEqual(len(self.docs), 96)
        self.assertEqual(len(self.refs), 432)
        self.assertEqual(self.meta["counts"]["word_uses"], 2976)
        self.assertEqual(self.meta["counts"]["words"], 1670)
        cells = Counter((d["kind"], d["focus"], d["style"]) for d in self.docs)
        self.assertEqual(len(cells), 48)
        self.assertEqual(set(cells.values()), {2})
        for field in text.FIELDS:
            values = [doc["reference"][field] for doc in self.docs]
            self.assertEqual(values.count(None), 12)
            ascii_count = sum(any(c.isascii() and c.isdecimal() for c in v) for v in values if v)
            self.assertEqual(ascii_count, 42)
            if field == text.FIELDS[0]:
                self.assertTrue(all(v[0] in "০0" for v in values if v))

    def test_every_literal_and_duplicate(self):
        seen = Counter()
        for doc in self.docs:
            source = doc["source"]
            labels = [self.refs[key]["label"] for key in doc["lines"]]
            self.assertTrue(source == "\n".join(labels) == unicodedata.normalize("NFC", source))
            self.assertFalse(set(source) - set(text.ALPHABET + "\n"))
            fields = dict.fromkeys(text.FIELDS)
            values = []
            for label, row in zip(labels, doc["roles"], strict=True):
                if row["role"] == "heading":
                    self.assertTrue(all(row[k] is None for k in ("first", "stop", "start", "end", "field")))
                    continue
                value = source[row["start"]:row["end"]]
                self.assertTrue(value == " ".join(label.split()[row["first"]:row["stop"]]))
                values.append(value)
                if row["field"] is not None:
                    self.assertEqual(source.count(value), 1)
                    fields[row["field"]] = value
                    self.assertEqual(dict(zip(text.FIELDS, (t for t, _ in text.TARGET)))[row["field"]], row["role"])
            self.assertTrue(fields == doc["reference"])
            self.assertEqual(len(set(values)), 6 if doc["duplicate"] else 7)
            self.assertTrue(all(source.count(v) == values.count(v) for v in values))
            seen[doc["kind"], doc["duplicate"]] += 1
        self.assertEqual(len(seen), 8)
        self.assertEqual(set(seen.values()), {12})

    def test_one_changed_word_and_correct_missingness(self):
        for a, b in zip(self.docs[::2], self.docs[1::2], strict=True):
            self.assertEqual((a["member"], b["member"]), ("A", "B"))
            for key in ("pair", "kind", "focus", "style", "duplicate", "changed_line", "changed_word"):
                self.assertEqual(a[key], b[key])
            i, j = a["changed_line"], a["changed_word"]
            self.assertEqual([n for n, ids in enumerate(zip(a["lines"], b["lines"])) if ids[0] != ids[1]], [i])
            x, y = (self.refs[d["lines"][i]] for d in (a, b))
            self.assertEqual([n for n, z in enumerate(zip(x["words"], y["words"])) if z[0] != z[1]], [j])
            self.assertNotEqual(x["words"][j]["text"], y["words"][j]["text"])
            changed_fields = {k for k in text.FIELDS if a["reference"][k] != b["reference"][k]}
            expected = {a["focus"]} if a["kind"] in ("value", "role") else set()
            self.assertEqual(changed_fields, expected)
            for doc in (a, b):
                absent = a["kind"] == "absent" or (a["kind"] == "role" and doc is b)
                self.assertEqual({k for k, v in doc["reference"].items() if v is None},
                                 {a["focus"]} if absent else set())

    def test_blind_inventory_and_hashes(self):
        manifest = list(map(json.loads, self.files["inputs/manifest.jsonl"].splitlines()))
        self.assertEqual(len(manifest), 432)
        self.assertTrue([r["id"] for r in manifest] == sorted(self.refs))
        self.assertTrue(all(self.meta[k] == v for k, v in pages.EXPECTED.items()))
        for row in manifest:
            self.assertEqual(set(row), set(pages.BLIND))
            self.assertTrue(row["img"] == row["id"] + ".png")
            self.assertTrue(row["id"] == row["image_sha256"] == text.digest(self.files["inputs/" + row["img"]]))
            self.assertTrue(all(row[k] == self.refs[row["id"]][k] for k in row))
        for kind in ("images", "labels"):
            raw = self.files[kind + ".sha256"]
            self.assertEqual(self.meta[kind + "_sha256"], text.digest(raw))
            values = raw.decode("ascii").splitlines()
            expected = sorted(self.refs if kind == "images" else
                              [text.digest(r["label"].encode()) for r in self.refs.values()])
            self.assertTrue(values == expected)

    def test_all_ink_owned_once(self):
        for row in self.refs.values():
            with Image.open(BytesIO(self.files["inputs/" + row["img"]])) as image:
                self.assertEqual(image.mode, "L")
                self.assertEqual(image.size, (row["width"], row["height"]))
                self.assertFalse(image.info)
                background = Image.new("L", image.size, image.getpixel((0, 0)))
                diff = ImageChops.difference(image, background)
                prev = 0
                for word in row["words"]:
                    a, b, c, d = word["box"]
                    self.assertTrue(prev < a < c < image.width and 0 < b < d < image.height)
                    self.assertEqual(diff.crop(word["box"]).getbbox(), (0, 0, c - a, d - b))
                    diff.paste(0, word["box"])
                    prev = c
                self.assertIsNone(diff.getbbox())
                self.assertTrue(row["label"] == " ".join(w["text"] for w in row["words"]))

    def test_collision_and_ledger_checks(self):
        for label, image in (({"prior"}, set()), (set(), {"image"})):
            with self.assertRaises(ValueError):
                pages.disjoint({"prior"}, {"image"}, dict(labels=label, images=image))
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            pages.denied(Path(folder))

    def test_no_overwrite_or_extra_files(self):
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "private"
            files = {"inputs/manifest.jsonl": b"{}\n", "metadata.json": b"{}\n"}
            pages.stage(destination, files)
            with self.assertRaises(FileExistsError):
                pages.stage(destination, files)
            (destination / "inputs" / "extra").touch()
            with self.assertRaises(ValueError):
                pages.verify(destination, files)
