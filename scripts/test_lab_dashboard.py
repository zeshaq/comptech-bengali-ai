"""LAB-01 tests with synthetic DATA-01 aggregates only."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from datetime import date
from pathlib import Path
from unittest.mock import patch

from scripts import lab_dashboard as dashboard


TODAY = date(2026, 12, 26)


def fixture():
    return dict(schema=1, date="2026-12-25", collections=3, pdfs=7, distinct=5,
                extra_copies=2, duplicate_groups=1, pages=14,
                groups={"books": dict(files=5, pages=14, held_out=1),
                        "personal": dict(files=2, failed=2)})


class DashboardTests(unittest.TestCase):
    def test_inventory(self):
        html = dashboard.render(fixture(), TODAY)
        for label in ("2026-12-25", "1 day", "Pending", "Unknown", "14",
                      "Books", "Personal", "Synthetic", "Read-only"):
            self.assertIn(label, html)
        for element in ("<script", "<form", "http:", "https:", "href=", "src="):
            self.assertNotIn(element, html.lower())

    def test_freshness_and_partial_counts(self):
        html = dashboard.render(fixture(), date(2027, 1, 2))
        self.assertIn(">Stale</mark>", html)
        self.assertIn("4 of 7", html)
        self.assertIn("2 unreadable", html)
        self.assertIn("1 held out", html)
        self.assertIn("Unknown</td>", html)
        self.assertIn(">0</td>", html)
        self.assertIn(">Current</mark>", dashboard.render(fixture(), date(2027, 1, 1)))

    def test_invalid_snapshots(self):
        for change in (dict(schema=True), dict(schema=2), dict(date="2026-12-27"),
                       dict(date="2026-02-30"), dict(date="<script>"), dict(pdfs=8),
                       dict(collections=-1), dict(pages=13), dict(distinct=4),
                       dict(extra_copies=1), dict(duplicate_groups=3),
                       dict(duplicate_groups=0), dict(groups=[]), dict(groups={}),
                       dict(sha256={}), dict(path="private")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                dashboard.render(fixture() | change, TODAY)
        for key in fixture():
            data = fixture()
            del data[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                dashboard.render(data, TODAY)

    def test_invalid_groups(self):
        for change in (dict(files=5.0), dict(files=False), dict(pages="14"),
                       dict(held_out=-1), dict(failed=5), dict(failed=4),
                       dict(pages=3), dict(records=[]), dict(rights="approved")):
            data = fixture()
            data["groups"]["books"].update(change)
            data["pages"] = data["groups"]["books"]["pages"]
            with self.subTest(change=change), self.assertRaises(ValueError):
                dashboard.render(data, TODAY)
        data = fixture()
        data["groups"]["<img>"] = data["groups"].pop("books")
        with self.assertRaises(ValueError):
            dashboard.render(data, TODAY)

    def test_demo(self):
        html = dashboard.render(dashboard.demo(), TODAY)
        self.assertEqual(html.count('<th scope="row">'), 5)
        self.assertIn("35 of 40 PDFs inspected", html)
        self.assertIn("Counted pages<strong>432</strong>", html)

    def test_no_inspected_files(self):
        data = fixture()
        data.update(pages=0, groups={"books": dict(files=7, held_out=7)})
        html = dashboard.render(data, TODAY)
        self.assertIn("Counted pages<strong>Unknown</strong>", html)
        self.assertIn("0 of 7 PDFs inspected", html)

    @patch.object(dashboard, "date", wraps=date)
    def test_reimport_and_failure_preserve_last_good_file(self, clock):
        clock.today.return_value = TODAY
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "inventory.html"
            raw = json.dumps(fixture())
            for attempt in range(2):
                with patch("sys.stdin", io.StringIO(raw)):
                    self.assertEqual(dashboard.main([str(output)]), 0)
                if attempt == 0:
                    first = output.read_bytes()
                self.assertEqual(output.read_bytes(), first)
            for bad in ("private!", raw.replace('{"schema"', '{"schema":1,"schema"'),
                        json.dumps(fixture() | dict(pdfs=0)), "null"):
                errors = io.StringIO()
                with patch("sys.stdin", io.StringIO(bad)), redirect_stderr(errors):
                    self.assertEqual(dashboard.main([str(output)]), 1)
                self.assertIn("Import failed", errors.getvalue())
                self.assertNotIn("private", errors.getvalue())
                self.assertEqual(output.read_bytes(), first)
            self.assertEqual(list(output.parent.iterdir()), [output])


class ResearchTests(unittest.TestCase):
    def setUp(self):
        self.data = dashboard.reviewed_snapshot()

    def test_replay(self):
        page = dashboard.research(self.data, TODAY)
        for text in ("Keep offline", "+75", "2,543", "20,206", "2,459", "83", "180"):
            self.assertIn(text, page)
        self.assertNotIn("<script", page)

    def test_invalid_evidence(self):
        for key, value in (("words_read", 20207), ("calls", 4900),
                           ("changes", 300), ("private", "text"), ("pages", True)):
            data = json.loads(json.dumps(self.data))
            data["ocr"]["selective"][key] = value
            with self.assertRaises(ValueError):
                dashboard.research(data, TODAY)
        self.data["cpu"][-1]["parity"] = False
        with self.assertRaises(ValueError):
            dashboard.research(self.data, TODAY)

    def test_unreviewed_import_preserves_dashboard(self):
        with tempfile.TemporaryDirectory() as folder:
            page = Path(folder)/"lab.html"
            self.assertEqual(dashboard.main(["--results", str(page)]), 0)
            first = page.read_bytes()
            with patch.object(dashboard, "reviewed_snapshot", return_value={}), redirect_stderr(io.StringIO()):
                self.assertEqual(dashboard.main(["--results", str(page)]), 1)
            self.assertEqual(page.read_bytes(), first)
