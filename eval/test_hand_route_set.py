"""Invented masks and local fonts. These tests never read a handwriting dataset."""
from collections import Counter
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

if __package__:
    from . import hand_route_set as panel
else:
    import hand_route_set as panel


class Matches(unittest.TestCase):
    def test_balanced_groups_and_missing_zero(self):
        sheets = {i: dict.fromkeys(panel.DIGITS[1 if i < 3 else 0:]) for i in range(41)}
        rows = list(panel.plan(sheets))
        self.assertEqual(rows, list(panel.plan(sheets)))
        self.assertEqual(len(rows), 574)
        self.assertEqual(len({(s, text) for s, text, *_ in rows}), 574)
        for sheet, chars in sheets.items():
            groups = [(text, kind) for s, text, kind, *_ in rows if s == sheet]
            self.assertEqual(Counter(k for _, k in groups), dict.fromkeys(panel.KINDS, 2))
            self.assertEqual({len(t) for t, _ in groups}, set(range(1, 7)))
            self.assertEqual(sum(len(t) > 1 and t[0] == "০" for t, _ in groups), 4 if "০" in chars else 0)
            self.assertTrue(all(set(t) <= chars.keys() for t, _ in groups))
            self.assertTrue(all(len(t) >= 2 for t, k in groups if k == "mixed"))
            self.assertTrue(all(len(set(t)) < 3 for t, _ in groups if len(t) == 3))
            self.assertTrue(any(c == d for t, _ in groups for c, d in zip(t, t[1:])))

    def test_mixed_changes_one_slot_and_preserves_neighbours(self):
        digit = np.full((22, 16), 255, np.uint8)
        letter = np.full((25, 22), 150, np.uint8)
        pair = panel.shapes({"২": digit}, {"ক": letter}, "২২২", "mixed", 0, 2, random.Random(0))
        self.assertEqual([a is b for a, b in zip(*pair)], [True, False, True])
        for view, (a, b) in panel.render(pair, None, 181):
            y, x = np.where(a != b)
            self.assertGreater(len(x), 0)
            self.assertGreaterEqual(y.min(), 8)
            self.assertLess(y.max(), len(a)-8)
            # The same two unmodified masks remain visible on either side.
            threshold = 207 if view == "faint" else 150
            self.assertLess(a[:, :x.min()].min(), threshold)
            self.assertLess(a[:, x.max()+1:].min(), threshold)

    def test_matched_variants_blank_and_mark(self):
        mask = np.full((20, 16), 255, np.uint8)
        masks = [mask, mask]
        control = dict(panel.render((masks, masks), None, 821))
        blank = dict(panel.render((masks, []), None, 821))
        self.assertEqual(tuple(control), panel.VIEWS)
        for view, (pos, bg) in blank.items():
            self.assertEqual((pos.shape, pos.dtype), (bg.shape, np.uint8))
            for expected in control[view]:
                np.testing.assert_array_equal(expected, pos)
            self.assertTrue(np.all(bg >= pos))
            self.assertLess(pos.min(), bg.min())
            for mark in ("rule", "square", "cross", "bar"):
                _, ink = dict(panel.render((masks, []), mark, 821))[view]
                self.assertTrue(np.all(ink <= bg))
                self.assertTrue(np.any(ink != bg))
        deltas = {v: b-a for v, (a, b) in blank.items()}
        np.testing.assert_array_equal(deltas["normal"] > 0, deltas["faint"] > 0)
        self.assertGreater(deltas["normal"].max(), deltas["faint"].max())
        self.assertGreater(np.count_nonzero(deltas["normal"]), np.count_nonzero(deltas["small"]))

    def test_distinct_print_glyphs_without_fallback(self):
        for name in panel.FONTS:
            masks = [panel.printed(name, c) for c in "0123456789" + panel.DIGITS + "অকAq"]
            self.assertEqual(len({m.tobytes() for m in masks}), len(masks))
            self.assertTrue(all(m.ndim == 2 and m.max() > 0 for m in masks))

    def test_sealed_files_and_private_reference_separation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "sample"
            raw = cv2.imencode(".png", np.ones((8, 32), np.uint8))[1].tobytes()
            key = panel.digest(raw)
            item = dict(id=key, img=key+".png", image_sha256=key, width=32, height=8)
            ref = dict(item, group="g", sheet="s", kind="digits", view="small", label="৮")
            inputs, labels = panel.packed([item]), panel.packed([ref])
            with patch.object(panel, "INPUTS", panel.digest(inputs)), \
                 patch.object(panel, "REFERENCES", panel.digest(labels)), \
                 patch.object(panel, "build", return_value=({item["img"]: raw}, inputs, labels)):
                panel.prepare(None, root)
                self.assertEqual(panel.load(root), ([item], [ref]))
                with self.assertRaises(ValueError):
                    panel.prepare(None, root)
                leaked = root / "inputs/refs"
                leaked.write_bytes(labels)
                with self.assertRaises(ValueError):
                    panel.load(root)
                leaked.unlink()
                (root / "inputs" / item["img"]).write_bytes(raw+b"x")
                with self.assertRaises(ValueError):
                    panel.load(root)
                with self.assertRaises(ValueError):
                    panel.check_pins(inputs, inputs)
