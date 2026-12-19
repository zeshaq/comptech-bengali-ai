"""Tests for the Prep 115 harness that need no Reader engine and no dataset."""
import tempfile
import unittest
from pathlib import Path

import prep115 as t


class _Doc:
    def __init__(self, w, h, o=1):
        self.source_width, self.source_height, self.orientation = w, h, o
        self.image_base64 = "img"


class _Docs:
    def __init__(self, doc=None, exc=None):
        self._doc, self._exc = doc, exc

    def render_pages(self, data, media, first_page, last_page, max_pages, deadline):
        if self._exc is not None:
            raise self._exc
        return (self._doc,)


class _Png:
    def decode(self, b64):
        return (100, 200, 3)


class _Engine:
    def __init__(self, doc=None, exc=None):
        self.documents = _Docs(doc, exc)
        self.png = _Png()


class _Pages:
    def __init__(self, bands, error, crops):
        self._bands, self._error, self._crops = bands, error, crops

    def prepare(self, engine, b64, index, nonce):
        return {"bands": self._bands, "error": self._error}, None, self._crops


class _RenderError(Exception):
    code = "BAD_SIZE"


def _bands(heights):
    return [{"bounds": [0, 10, 50, 10 + h]} for h in heights]


class ProbeRows(unittest.TestCase):
    def test_probe_rows(self):
        rows = [{"id": str(i)} for i in range(137)]
        picked = t.probe_rows(rows)
        self.assertEqual(len(picked), 24)
        self.assertEqual([r["id"] for r in picked], [str(i) for i in range(0, 120, 5)])
        self.assertEqual(len(t.probe_rows([{"id": str(i)} for i in range(10)])), 10)
        self.assertEqual(len(t.probe_rows([{"id": str(i)} for i in range(24)])), 24)


class PreparePage(unittest.TestCase):
    def test_prepare_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "p.jpg"
            image.write_bytes(b"jpeg-bytes")
            row = {"id": "b/p1", "split": "dev", "book": "b", "image": str(image),
                   "lines": ["a", "b"]}
            real_pages = t.pages
            try:
                t.pages = _Pages(_bands([30, 50, 70]), None, ["c1", "c2", "c3"])
                record = t.prepare_page(_Engine(_Doc(1420, 2096)), row)
                self.assertEqual(record, {
                    "id": "b/p1", "split": "dev", "book": "b",
                    "source": [1420, 2096], "rendered": [100, 200], "orientation": 1,
                    "error": None, "bands": 3, "transcript_lines": 2,
                    "heights": [30, 50, 70], "over_cap": 0, "crops": 3})
                t.pages = _Pages(_bands([30, 700]), "model_input_size", [])
                record = t.prepare_page(_Engine(_Doc(700, 900)), row)
                self.assertEqual(record["error"], "model_input_size")
                self.assertEqual(record["heights"], [30, 700, 700])
                self.assertEqual(record["over_cap"], 1)
                t.pages = _Pages([], "too_many_lines", [])
                record = t.prepare_page(_Engine(_Doc(700, 900)), row)
                self.assertIsNone(record["heights"])
                self.assertEqual(record["over_cap"], 0)
                t.pages = _Pages(_bands([30]), None, ["c"])
                record = t.prepare_page(_Engine(exc=_RenderError("x")), row)
                self.assertEqual(record, {"id": "b/p1", "split": "dev", "book": "b",
                                          "render_error": "_RenderError:BAD_SIZE"})
            finally:
                t.pages = real_pages


class Usable(unittest.TestCase):
    def _rec(self, bands=10, lines=10, error=None, render_error=None, heights=(10, 50, 100),
             over_cap=0):
        r = {"id": "b/p1", "split": "dev", "book": "b", "error": error, "bands": bands,
             "transcript_lines": lines, "heights": list(heights) if heights else None,
             "over_cap": over_cap}
        if render_error:
            r["render_error"] = render_error
        return r

    def test_usable(self):
        self.assertTrue(t.usable(self._rec()))
        self.assertFalse(t.usable(self._rec(error="model_input_size")))
        self.assertFalse(t.usable(self._rec(render_error="X:Y")))
        self.assertFalse(t.usable(self._rec(bands=8)))
        self.assertTrue(t.usable(self._rec(bands=9)))
        self.assertTrue(t.usable(self._rec(bands=11)))
        self.assertFalse(t.usable(self._rec(over_cap=1)))
        self.assertFalse(t.usable(self._rec(heights=(10, 50, 257), over_cap=1)))
        self.assertTrue(t.usable(self._rec(heights=(10, 50, 256))))
        self.assertFalse(t.usable(self._rec(bands=0, heights=None)))


class Summary(unittest.TestCase):
    def test_summary(self):
        records = [
            {"id": "1", "error": None, "bands": 10, "transcript_lines": 10,
             "heights": [10, 50, 100], "over_cap": 0},
            {"id": "2", "error": "model_input_size", "bands": 6, "transcript_lines": 48,
             "heights": [12, 83, 1131], "over_cap": 1},
            {"id": "3", "error": None, "bands": 11, "transcript_lines": 28,
             "heights": [37, 73, 209], "over_cap": 0},
            {"id": "4", "error": "too_many_lines", "bands": 0, "transcript_lines": 27,
             "heights": None, "over_cap": 0},
            {"id": "5", "render_error": "TimeoutError:DEADLINE"},
        ]
        s = t.summary(records)
        self.assertEqual(s["pages"], 5)
        self.assertEqual(s["prepared"], 2)
        self.assertEqual(s["usable"], 1)
        self.assertEqual(s["errors"], {"model_input_size": 1, "too_many_lines": 1})
        self.assertEqual(s["render_errors"], {"TimeoutError:DEADLINE": 1})


if __name__ == "__main__":
    unittest.main()