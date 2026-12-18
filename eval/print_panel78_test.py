"""Invented source, pixel and custody checks. No archived examples or predictions."""
from collections import defaultdict
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import print_panel78 as panel
else:
    import print_panel78 as panel

k, t = panel.k, panel.t


class Guards(unittest.TestCase):
    def test_reusable_family_is_not_a_compound_exemption(self):
        pool = defaultdict(set)
        bank = k.decks("dev", pool, Random(780))
        heading, name = (bank[role, "en"][0] for role in ("heading", "compound"))
        pool["families"].update(map(t.spacing.family, (heading, name)))
        pool["words"].update(k.key(x) for x in (heading+":", name.upper()))
        draw, words, families = panel.vocabulary(pool, bank)
        self.assertTrue(t.allowed(heading+":", draw, panel.BAND))
        self.assertIn(k.key(heading+":"), words)
        self.assertNotIn(t.spacing.family(name), families)
        self.assertNotIn(name, bank["compound", "en"])
        self.assertFalse(t.allowed(name, draw, panel.BAND))

    def test_numeric_alias_guards_include_each_piece_and_union(self):
        pool = defaultdict(set)
        pair = k.draw_number(Random(781), panel.BAND, set(), pool, "code", "alternating", True)
        parts = [*pair, "".join(pair)]
        for value in parts:
            raw = k.digits(value)
            digits = raw.lstrip("0")
            self.assertTrue(k.numeric_ok(value, pool, set(), panel.BAND))
            for key, prior in (("values", raw), ("values", digits), ("aliases", digits.zfill(24)),
                               ("families", "#"+digits), ("labels", digits.zfill(18).translate(t.cw.TO_BN))):
                blocked = k.inventories()
                blocked[key].add(k.key(prior))
                draw, _, _ = panel.vocabulary(blocked, {})
                self.assertFalse(k.numeric_ok(value, draw, set(), panel.BAND))
        self.assertEqual(t.values(*pair),
                         {k.key(x) for token in parts for x in (k.digits(token), k.digits(token).lstrip("0"))})

    def test_missing_historical_list_and_training_overlap_fail(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                panel.history(Path(tmp))
        for kind in k.inventories():
            used = k.inventories()
            used[kind].add(k.key("synthetic"))
            with patch.object(t.sy, "exclusions", return_value=({k.key("synthetic")}, [])):
                self.assertRaisesRegex(ValueError, "exposure", panel.exposure, Path("."), used)


class Pixels(unittest.TestCase):
    def test_support_invariant_to_paper_and_indentation(self):
        def marks(start, offset, ink):
            bg = np.full((7, 21), 225+start, np.uint8)
            image = bg.copy()
            image[2:5, start:start+2] -= ink
            image[1:6, start+offset] -= ink//2
            return panel.ink_keys(bg, image)
        self.assertEqual(marks(2, 6, 44), marks(4, 6, 159))
        self.assertNotEqual(marks(2, 6, 44)[0], marks(2, 8, 44)[0])
        self.assertEqual(marks(2, 6, 44)[1], marks(2, 8, 44)[1])
        blank = np.full((8, 11), 213, dtype=np.uint8)
        self.assertIsNone(panel.ink_keys(blank, blank))
        self.assertRaises(ValueError, panel.ink_keys, blank, blank+1)
        self.assertNotEqual(panel.digest_pixels(blank), panel.digest_pixels(blank.reshape(11, 8)))

    def test_dimension_rejection_uses_either_existing_key(self):
        for rule in (False, True):
            row = dict(group="sample", ruled=rule)
            size, backup = (811, 90), (792, 95)
            bg, _ = panel.old.canvas(dict(row, dimensions=size), "negative")
            for knd, stamp in (("pixels", panel.digest_pixels(np.asarray(bg))),
                               ("images", panel.old.previous.png(bg)[0]["id"])):
                pool = defaultdict(set)
                pool[knd].add(stamp)
                self.assertEqual(panel.dimensions(row, [backup, size], pool), backup)
                self.assertRaises(ValueError, panel.dimensions, row, [size], pool)
                self.assertRaisesRegex(ValueError, "grayscale", panel.characterize,
                                       None, {}, pool, pool)

    def test_measured_views_preserve_the_same_ink(self):
        base = dict(group="sample", dimensions=(1360, 104), face="Sans", size=29, ruled=False)
        en = dict(kind="en", tokens=["Office:", "thin", "screws"], roles=["heading", "modifier", "item"])
        target = dict(en, kind="target", script="block", pair=["০৮৫৬১৯৩", "991157"], slot=1)
        for paper in panel.PAPER:
            row = dict(base, paper=paper)
            for piece, views in ((en, k.VIEWS), (target, k.CODES)):
                bg, _ = panel.old.canvas(row, piece["kind"])
                all_keys, bands = [], list(panel.old.render(row, piece, "dev"))
                self.assertEqual(tuple(r["view"] for _, r in bands), views)
                for image, ref in bands:
                    all_keys.append(panel.ink_keys(np.asarray(bg), np.asarray(image)))
                    boxes = [w["box"] for w in ref["words"]]
                    self.assertTrue(all(a[2] < b[0] for a, b in zip(boxes, boxes[1:])))
                self.assertEqual([len(set(group)) for group in zip(*all_keys)], [4, 1])
            for single, pair in (bands[:2], bands[2:]):
                self.assertEqual(single[1]["code_indices"], [1])
                self.assertEqual(pair[1]["code_indices"], [1, 2])
                self.assertEqual(single[1]["words"][0], pair[1]["words"][0])
                self.assertEqual(single[1]["words"][-1], pair[1]["words"][-1])


class Custody(unittest.TestCase):
    def test_external_pin_and_owner_only_storage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"new"
            store = panel.old.Storage(root, "inputs", False)
            store.save("summary.json", b"{}")
            self.assertRaisesRegex(ValueError, "pin", panel.load, root, "0"*64)
            self.assertRaises(FileExistsError, panel.old.Storage, root, "inputs", False)
            receipt = root/"summary.json"
            receipt.chmod(0o644)
            self.assertRaises(ValueError, panel.private, receipt)
            receipt.chmod(0o600)
            replay = panel.old.Storage(root, "inputs", True)
            self.assertRaises(ValueError, replay.save, "summary.json", b"[]")
            link = root/"alias"
            link.symlink_to(receipt)
            self.assertRaises(ValueError, panel.private, link)


if __name__ == "__main__":
    unittest.main()
