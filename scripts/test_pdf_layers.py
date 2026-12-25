import shutil
from pathlib import Path
import tempfile
import unittest

from . import pdf_layers


@unittest.skipUnless(all(shutil.which(x) for x in ("pdftotext", "pdfimages", "pdftoppm")),
                     "Requires Poppler tools")
class Layers(unittest.TestCase):
    def test_real_layers_and_misleading_overlay(self):
        try:
            import cairo
        except ImportError:
            self.skipTest("Requires pycairo for fixture generation")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "layers.pdf"
            surface = cairo.PDFSurface(str(path), 240, 120)
            page = cairo.Context(surface)
            page.show_page()
            image = cairo.ImageSurface(cairo.FORMAT_RGB24, 200, 90)
            ink = cairo.Context(image)
            ink.set_source_rgb(1, 1, 1)
            ink.paint()
            ink.set_source_rgb(0, 0, 0)
            ink.move_to(10, 40)
            ink.show_text("007")
            for overlay in (False, True):
                page.set_source_surface(image, 0, 0)
                page.paint()
                if overlay:
                    page.set_source_rgb(1, 1, 1)
                    page.move_to(10, 80)
                    page.show_text("999")
                page.show_page()
            page.set_source_rgb(0, 0, 0)
            page.move_to(10, 40)
            page.show_text("007")
            page.show_page()
            surface.finish()
            rows = list(pdf_layers.inspect(path, 4))
            self.assertEqual([r["kind"] for r in rows], ["blank", "image", "mixed", "text"])
            self.assertEqual(rows[2]["characters"], 3)
            self.assertFalse(any(r["text_verified"] or r["geometry_verified"] for r in rows))
            with self.assertRaises(ValueError):
                list(pdf_layers.inspect(path, 5))

    def test_selection_and_receipt(self):
        import json
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            catalogue = root / "catalogue"
            directory = root / "input"
            catalogue.mkdir()
            directory.mkdir()
            selected = root / "approved"
            source = directory / "one.pdf"
            source.write_bytes(b"one")
            sha = pdf_layers.digest(source)
            selected.write_text(sha)
            ledger = catalogue / "pdfs.jsonl"
            row = dict(family="BangladeshGazette2026", id="a", sha256=sha,
                       disposition="review", pages=1)
            for i, entries in enumerate(([row, row], [dict(row, disposition="held-out")], [row])):
                ledger.write_text("".join(json.dumps(x) + "\n" for x in entries))
                pdf_layers.publish(catalogue, dict(schema=1, sha256={"pdfs.jsonl": pdf_layers.digest(ledger)}))
                out = root / str(i)
                with patch.object(pdf_layers, "inspect", return_value=[dict(kind="text")]) as read:
                    if i < 2:
                        with self.assertRaises(ValueError):
                            pdf_layers.audit(catalogue, directory, selected, out)
                        read.assert_not_called()
                    else:
                        snapshot = pdf_layers.digest(selected)
                        def change_selection(*args):
                            selected.write_text("changed")
                            return [dict(kind="text")]

                        read.side_effect = change_selection
                        receipt = pdf_layers.audit(catalogue, directory, selected, out)
                        self.assertEqual(receipt["selection"], snapshot)
                        self.assertEqual(receipt["classes"], {"text": 1})
                        self.assertEqual(receipt["layers"], pdf_layers.digest(out / "layers.jsonl"))
