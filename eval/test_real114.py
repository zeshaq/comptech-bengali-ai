"""Tests for the Real 114 harness that need no dataset, no OpenCV and no model."""
import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import real114 as t


def _docx(root, book, page, body):
    """A minimal .docx with the given document body and a dummy image beside it."""
    (root / "Word Folder" / book).mkdir(parents=True, exist_ok=True)
    (root / "Image Folder" / book).mkdir(parents=True, exist_ok=True)
    docx = root / "Word Folder" / book / (page + ".docx")
    xml = ('<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
           "<w:body>" + body + "</w:body></w:document>")
    with zipfile.ZipFile(docx, "w") as z:
        z.writestr("word/document.xml", xml)
    (root / "Image Folder" / book / (page + ".jpg")).write_bytes(b"\xff\xd8\xff\xd9")
    return docx


class Index(unittest.TestCase):
    def test_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            books = ("Delta", "Iota")
            dev = next(b for b in books if hashlib.sha256(b.encode()).digest()[0] < 32)
            test = next(b for b in books if hashlib.sha256(b.encode()).digest()[0] >= 32)
            _docx(root, dev, "p1", "<w:p><w:t>hello</w:t><w:br/><w:t>world</w:t></w:p>"
                                   "<w:p><w:tab/><w:t>tab</w:t></w:p>")
            _docx(root, dev, "p2", "<w:p><w:t></w:t></w:p>")
            _docx(root, test, "p1", "<w:p><w:t>ek</w:t></w:p>")
            _docx(root, test, "lone", "<w:p><w:t>no image</w:t></w:p>")
            (root / "Image Folder" / test / "lone.jpg").unlink()
            (root / "Word Folder" / test / "empty.docx").write_bytes(b"")
            (root / "Image Folder" / test / "empty.jpg").write_bytes(b"x")
            rows = t.index(root)
            by_id = {row["id"]: row for row in rows}
            self.assertEqual(set(by_id), {f"{dev}/p1", f"{dev}/p2", f"{test}/p1"})
            self.assertEqual([row["id"] for row in rows], sorted(by_id))
            self.assertEqual(by_id[f"{dev}/p1"]["lines"], ["hello", "world", "tab"])
            self.assertEqual(by_id[f"{dev}/p1"]["split"], "dev")
            self.assertEqual(by_id[f"{dev}/p1"]["image"], str(root / "Image Folder" / dev / "p1.jpg"))
            self.assertEqual(by_id[f"{dev}/p2"]["lines"], [])
            self.assertEqual(by_id[f"{test}/p1"]["lines"], ["ek"])
            self.assertEqual(by_id[f"{test}/p1"]["split"], "test")


class SetAside(unittest.TestCase):
    def test_set_aside(self):
        wide = {"transcript_lines": 10, "bands": [{}] * 10, "size": [1200, 1600]}
        self.assertIsNone(t.set_aside(wide))
        self.assertEqual(t.set_aside({**wide, "transcript_lines": 14}), "lines")
        self.assertEqual(t.set_aside({**wide, "size": [999, 1600]}), "width")
        self.assertEqual(t.set_aside({**wide, "transcript_lines": 14, "size": [999, 1600]}), "both")
        self.assertIsNone(t.set_aside({**wide, "transcript_lines": 13}))
        self.assertIsNone(t.set_aside({**wide, "size": [1000, 1600]}))


class ByteContracts(unittest.TestCase):
    def test_manifest_line(self):
        key = "ab" * 32
        self.assertEqual(t._manifest_line(key, 10, 20),
                         '{"height": 20, "id": "' + key + '", "image_sha256": "' + key
                         + '", "img": "' + key + '.png", "width": 10}\n')

    def test_lock_digest(self):
        lock = {"version": "real114-lock-1", "split": "test",
                "manifest_sha256": "ab" * 32, "ledger_sha256": "cd" * 32}
        self.assertEqual(t.lock_digest(lock), hashlib.sha256(
            b'{"ledger_sha256": "' + ("cd" * 32).encode() + b'", "manifest_sha256": "'
            + ("ab" * 32).encode() + b'", "split": "test", "version": "real114-lock-1"}').hexdigest())


class Tally(unittest.TestCase):
    LEDGER = [
        {"id": "b/p1", "book": "b", "bands": [{"id": "c1"}], "aside": False, "aside_reason": None},
        {"id": "b/p2", "book": "b", "bands": [{"id": "c2"}], "aside": True, "aside_reason": "width"},
        {"id": "c/p3", "book": "c", "bands": [{"id": "c3"}], "aside": False, "aside_reason": None},
    ]
    TRANSCRIPTS = {"b/p1": ["মোট ১২,৩০০ টাকা।"], "b/p2": ["বাদ"], "c/p3": ["হ্যাঁ"]}
    TEXTS = {"m": {"c1": "মোট ১২,৩০০ টাকা", "c3": "হ্যাঁ"}}

    def test_tally(self):
        readers = t.tally(self.LEDGER, self.TRANSCRIPTS, self.TEXTS)
        total = readers["m"]["total"]
        self.assertEqual(total["words"], 3)
        self.assertEqual(total["numbers"], 1)
        self.assertEqual(total["marks"], 1)
        self.assertEqual(total["words_read"], 3)
        self.assertEqual(total["numbers_read"], 1)
        self.assertEqual(total["marks_read"], 0)
        self.assertEqual(total["pages_scored"], 2)
        self.assertEqual(total["pages_sound"], 2)
        self.assertEqual(readers["m"]["books"]["b"]["pages_scored"], 1)
        self.assertEqual(readers["m"]["books"]["c"]["pages_scored"], 1)
        self.assertEqual(t.aside_counts(self.LEDGER), {"width": 1, "kept": 2})


class PairsVerdict(unittest.TestCase):
    def _sums(self, blur_words):
        return {f"{arm}-{seed}": {"words_read": blur_words if arm == "blur" else 10,
                                  "numbers_read": 5, "chars_matched": 100}
                for seed in t.SEEDS for arm in ("control", "blur")}

    def test_pairs_and_verdict(self):
        pair_sum = t.pairs(self._sums(blur_words=9))
        self.assertEqual(pair_sum["sum"], {"words_read": -6, "numbers_read": 0, "chars_matched": 0})
        self.assertEqual(pair_sum["1217"], {"words_read": -1, "numbers_read": 0, "chars_matched": 0})
        self.assertFalse(t.verdict(pair_sum["sum"])["met"])
        pair_sum = t.pairs(self._sums(blur_words=10))
        self.assertEqual(pair_sum["sum"], {"words_read": 0, "numbers_read": 0, "chars_matched": 0})
        self.assertTrue(t.verdict(pair_sum["sum"])["met"])


if __name__ == "__main__":
    unittest.main()