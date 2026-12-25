from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import document_catalogue as catalogue


class Catalogue(unittest.TestCase):
    def test_reserved_copy_and_private_output(self):
        with tempfile.TemporaryDirectory() as base:
            root = Path(base) / "input"
            out = Path(base) / "output"
            protected = root / "datasets/BanglaTextDetectionRecognition"
            protected.mkdir(parents=True)
            (protected / "sealed.jpg").write_bytes(b"do not read")
            for name in ("private-name.pdf", "copy.pdf"):
                (root / name).write_bytes(b"fixture")
            with patch.object(catalogue, "pages") as inspect:
                receipt = catalogue.build(root, out, {catalogue.digest(root / "copy.pdf")})
                with self.assertRaises(FileExistsError):
                    catalogue.build(root, out, set())
            inspect.assert_not_called()
            self.assertEqual(receipt["pages"], 0)
            self.assertEqual(receipt["extra_copies"], 1)
            rows = (out / "pdfs.jsonl").read_text()
            self.assertNotIn("private-name", rows)
            self.assertEqual([json.loads(x)["disposition"] for x in rows.splitlines()],
                             ["held-out", "held-out"])
            self.assertEqual(out.stat().st_mode & 0o777, 0o700)
            with self.assertRaises(ValueError):
                catalogue.build(root, root / "output", set())

    def test_cli_requires_reservation_decision(self):
        with tempfile.TemporaryDirectory() as base:
            root = Path(base) / "input"
            root.mkdir()
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                catalogue.main([str(root), str(Path(base) / "out")])

            (root / "file.pdf").write_bytes(b"fixture")
            out = Path(base) / "out"
            with patch.object(catalogue, "pages", return_value=3), redirect_stdout(StringIO()):
                catalogue.main([str(root), str(out), "--no-reserved-pdfs"])
            receipt = json.loads((out / "receipt.json").read_text())
            self.assertEqual(receipt["pages"], 3)
            self.assertEqual(receipt["reserved_pdf_count"], 0)
            self.assertEqual(receipt["sha256"]["pdfs.jsonl"], catalogue.digest(out / "pdfs.jsonl"))
