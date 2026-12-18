"""Contract and freeze checks for the synthetic receipt language panel."""

import hashlib
import json
import unittest
import unicodedata

import role93_panel as panel


SHA256 = "9e72e0ae376871bf4a085ec72f7e089aa9bc2bfe7c190853efdaadf93330bf62"


class PanelTest(unittest.TestCase):
    def test_shape_and_order(self):
        rows = panel.families()
        self.assertIs(type(rows), list)
        expected = ["id"] * 32 + ["total"] * 32 + ["date"] * 32
        self.assertEqual([row["field"] for row in rows], expected)
        for row in rows:
            self.assertIs(type(row), dict)
            self.assertEqual(set(row), {"field", "values"})
            self.assertIs(type(row["values"]), list)
            self.assertEqual(len(row["values"]), 4)

    def test_crossed_roles_and_statuses(self):
        rows = panel.families()
        for offset, sources in ((0, panel._ID), (32, panel._TOTAL), (64, panel._DATE)):
            self.assertEqual(len(sources), 32)
            for index, (target, other, current, withdrawn) in enumerate(sources, offset):
                with self.subTest(row=index):
                    self.assertNotEqual(target, other)
                    self.assertNotEqual(current, withdrawn)
                    self.assertEqual(current.count("{}"), 1)
                    self.assertEqual(withdrawn.count("{}"), 1)
                    expected = [
                        current.replace("{}", target),
                        withdrawn.replace("{}", target),
                        current.replace("{}", other),
                        withdrawn.replace("{}", other),
                    ]
                    self.assertEqual(rows[index]["values"], expected)

    def test_labels(self):
        labels = [s for row in panel.families() for s in row["values"]]
        self.assertEqual(len(set(labels)), 384)
        for i, label in enumerate(labels):
            with self.subTest(row=i // 4, position=i % 4):
                self.assertIs(type(label), str)
                self.assertTrue(1 <= len(label) <= 128)
                self.assertTrue(label.isprintable())
                self.assertEqual(label, unicodedata.normalize("NFC", label))
                self.assertEqual(label, " ".join(label.split()))
                self.assertFalse(any(c.isnumeric() for c in label))
                self.assertFalse(set(label).intersection(":—|=\u200c\u200d\n\r"))
                self.assertRegex(label, r"[\u0980-\u09ff]")
                self.assertNotRegex(label, r"[^\u0980-\u09ff ,()]")

    def test_fresh_results(self):
        expected = panel.families()
        changed = panel.families()
        changed[0]["values"].clear()
        changed[-1]["field"] = None
        changed.pop()
        self.assertEqual(panel.families(), expected)
        self.assertEqual(len(expected[0]["values"]), 4)
        self.assertEqual(expected[-1]["field"], "date")

    def test_frozen_digest(self):
        payload = json.dumps(
            panel.families(), sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
        self.assertEqual(hashlib.sha256((payload + "\n").encode("utf-8")).hexdigest(), SHA256)


if __name__ == "__main__":
    unittest.main()
