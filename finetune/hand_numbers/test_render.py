"""Synthetic unit tests. No dataset, evaluation, model or device access."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import render as r


def glyph(height, width):
    a = np.zeros((height, width), dtype=np.uint8)
    a[:, :width//4] = 221
    a[-height//4:, :] = 255
    return a


class RenderTests(unittest.TestCase):
    def test_schedule_partial_sheet_and_forced_cases(self):
        pool = {"one": dict.fromkeys(range(10)), "two": dict.fromkeys((1, 2, 3, 6, 8, 9))}
        order = r.plan(pool)
        self.assertEqual(order, r.plan(dict(reversed(list(pool.items())))))
        self.assertEqual(len(order), 512)
        for sheet, available in pool.items():
            words = [(ds, style) for s, ds, style in order if s == sheet]
            self.assertEqual({d for (d,), style in (x for x in words if len(x[0]) == 1)}, set(available))
            self.assertTrue(all(set(ds) <= available.keys() for ds, _ in words))
            conditions = Counter((len(ds), style) for ds, style in words)
            for size, count in enumerate(r.PER_LENGTH):
                self.assertEqual([conditions[size, k] for k in range(8)], [count//8]*8)
            leading = sum(len(ds) > 1 and ds[0] == 0 for ds, _ in words)
            self.assertGreaterEqual(leading, 40 if 0 in available else 0)
            self.assertGreaterEqual(sum(any(a == b for a, b in zip(ds, ds[1:])) for ds, _ in words), 40)

    def test_centers_nonoverlap_scale_and_determinism(self):
        for i in range(32):
            masks = [glyph(64, 172), glyph(115, 44), glyph(65, 61)] * 2
            plain, varied, info = r.render(masks, i%8, i)
            again = r.render(masks, i%8, i)
            self.assertEqual(info, again[2])
            for x, y in zip((plain, varied), again[:2], strict=True):
                self.assertEqual(x.shape, (48, 288))
                self.assertEqual(x.dtype, np.uint8)
                self.assertTrue(np.array_equal(x, y))
            self.assertFalse(np.array_equal(plain, varied))
            self.assertGreaterEqual(info["min_visible"], 12)
            end = 0
            for p, v in info["boxes"]:
                self.assertEqual((p[0]+p[2], p[1]+p[3]), (v[0]+v[2], v[1]+v[3]))
                self.assertNotEqual(p, v)
                for a, b, c, d in (p, v):
                    self.assertGreaterEqual(a-end, 3)
                    self.assertTrue(6 <= a < c <= 282 and 5 <= b < d <= 43)
                end = max(p[2], v[2])

    def test_blank_with_and_without_rule(self):
        for style in range(0, 8, 2):
            x, y, spec = r.render([], style, 33)
            u, v, ruled = r.render([], style+1, 33)
            self.assertTrue(np.all((x == 255) & (u == 255)))
            self.assertEqual(spec["boxes"], [])
            self.assertIsNone(ruled["min_visible"])
            self.assertLess(v.min(), y.min())

    def test_reject_empty_extreme_or_too_many(self):
        for masks in ([np.zeros((32, 32), dtype=np.uint8)], [glyph(5, 500)], [glyph(60, 60)]*7):
            with self.assertRaises(ValueError):
                r.render(masks, 1, 0)
        with self.assertRaises(ValueError):
            r.render([], 8, 0)

    def test_id_map_padding_and_ctc_lengths(self):
        self.assertEqual([int(r.hand.bps.CH[c])+1 for c in r.CLASS], list(range(1, 11)))
        y = np.array([[1, 10, 10, 0, 0, 0], [0]*6], dtype="<i4")
        n = np.array([3, 0], dtype="<i4")
        r.validate_targets(y, n)
        for bad in (np.array([2, 0]), np.array([2, 0], dtype="<i4"), n-1, n+1):
            with self.assertRaises(ValueError):
                r.validate_targets(y, bad)
        for invalid in (0, 11, -1):
            changed = y.copy()
            changed[0, 1] = invalid
            with self.assertRaises(ValueError):
                r.validate_targets(changed, n)

    def test_private_stage_arrays_and_replay(self):
        pool = {"artificial": {0: glyph(63, 62), 9: glyph(77, 41)}}
        with tempfile.TemporaryDirectory() as tmp, patch.object(r, "N", 256), \
                patch.object(r, "inventory", return_value=(pool, b"x\n", b"y\n")):
            dest = Path(tmp) / "new"
            report = r.prepare(None, None, dest)
            self.assertEqual(report, r.prepare(None, None, dest, verify=True))
            self.assertEqual(report["lengths"], list(r.PER_LENGTH))
            self.assertEqual(report["used_masks"], 2)
            self.assertEqual(dest.stat().st_mode & 0o077, 0)
            folder = dest / "train"
            pins = json.loads((folder / "hashes.json").read_bytes())
            self.assertEqual(set(pins), {"version", "n", "sha256"})
            self.assertEqual({x.name for x in folder.iterdir()}, {"hashes.json", *pins["sha256"]})
            for name, pin in pins["sha256"].items():
                self.assertEqual(r.digest(folder / name), pin)
            labels = np.load(folder / "targets.npy", allow_pickle=False)
            self.assertEqual(set(np.unique(labels)), {0, 1, 10})
            with self.assertRaises(ValueError):
                r.prepare(None, None, dest)
            with (folder / "varied.npy").open("r+b") as stream:
                stream.seek(-1, 2)
                last = stream.read(1)[0]
                stream.seek(-1, 2)
                stream.write(bytes([last ^ 1]))
            with self.assertRaisesRegex(ValueError, "replay"):
                r.prepare(None, None, dest, verify=True)


if __name__ == "__main__":
    unittest.main()
