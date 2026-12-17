"""Synthetic geometry, assignment and tamper cases only."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, ImageChops

if __package__:
    from . import print_spacing59 as study
else:
    import print_spacing59 as study

k = study.k


def ordinary():
    return dict(group="test", face="Sans", size=29, paper="strong", kind="en",
                roles=["heading", "modifier", "item"], tokens=["Bin:", "Bright", "Washers"])


class Assignment(unittest.TestCase):
    def test_padded_alias_inventories(self):
        def check(pool):
            return k.numeric_ok("AB-০১৪৫", pool, set(), range(256))
        pool = defaultdict(set)
        self.assertTrue(check(pool))
        for name, text in (("values", "145"), ("values", "145".zfill(24)),
                           ("labels", "০০০১৪৫"), ("words", "000145"), ("families", "#145")):
            pool[name].add(k.key(text))
            self.assertFalse(check(pool))
            pool[name].clear()
        self.assertRaises(ValueError, list, k.aliases("1"*25))

    def test_stripped_and_literal_bands(self):
        sample = "000806"
        band = {int(k.key(sample)[:2], 16)}
        self.assertFalse(k.numeric_ok(sample, defaultdict(set), set(), band))
        band.add(int(k.key("806")[:2], 16))
        self.assertTrue(k.numeric_ok(sample, defaultdict(set), set(), band))
        self.assertFalse(k.numeric_ok(sample, defaultdict(set), {k.key("806")}, band))

    def test_draw_and_reserve_union(self):
        pool, used = defaultdict(set), k.inventories()
        args = (k.BANDS["dev"], set(), pool, "code", "block", True)
        pair = k.draw_number(Random(59), *args)
        self.assertEqual(pair, k.draw_number(Random(59), *args))
        self.assertEqual(k.digits(pair[0])[0], "0")
        self.assertTrue(pair[0].isdecimal() and not pair[0].isascii() and pair[1].isascii())
        row = dict(kind="target", slot=0, pair=pair, tokens=[])
        k.reserve(row, "dev", pool, used)
        self.assertEqual(used["values"], k.t.values(*pair))
        self.assertRaises(ValueError, k.reserve, row, "dev", pool, used)

    def test_training_replacement(self):
        row = ordinary()
        bank = {(role, "en"): [s] for role, s in zip(row["roles"], ("Sell", "green", "boxes"))}
        blocked, pool = k.inventories(), defaultdict(set)
        rejected = []
        with patch.object(study, "paired_training", side_effect=[ValueError("Gap budget exceeded"), []]), \
             patch.object(k, "decks", return_value=bank):
            [(new, _)] = study.training_groups([row], pool, blocked, rejected)
        self.assertEqual(rejected[0]["attempt"], 0)
        self.assertEqual(new, dict(row, tokens=["Sell:", "green", "boxes"]))


class Rendering(unittest.TestCase):
    def test_preserve_ordinary(self):
        for paper in study.DARK:
            if paper == "noise":
                continue
            row = dict(ordinary(), paper=paper)
            views = study.paired_training(row)
            widths = []
            for image, ref, line, flags, _ in views:
                self.assertEqual(sum(flags), 2)
                boxes = [word["box"] for word in ref["words"]]
                self.assertLessEqual(abs(image.width-boxes[0][0]-boxes[-1][2]), 1)
                widths.append([r-l for (l, r), cut in zip(line.gaps, flags) if cut])
            self.assertEqual(len(set(map(tuple, widths))), 4)
            self.assertGreater(min(widths[0]), max(widths[1]))
            self.assertGreater(min(widths[1]), max(widths[2]))

    def test_changed_ownership_fails(self):
        row = ordinary()
        original = study.measured

        def measure(image, ref):
            line, flags, geom, sig = original(image, ref)
            return line, flags, geom, (*sig, ref["view"] == "middle")

        with patch.object(study, "measured", side_effect=measure):
            self.assertRaisesRegex(ValueError, "Mismatched", study.paired_training, row)

    def test_code_slots_and_compensation(self):
        row = dict(ordinary(), dimensions=(1750, 110), paper="noise")
        for slot in (0, 1, 3):
            piece = dict(row, kind="target", slot=slot, pair=["০৬৮৯০০", "068900"], script="block")
            views = list(study.render(row, piece, "dev"))
            self.assertEqual([ref["view"] for _, ref in views], list(k.CODES))
            for (a, one), (b, two) in (views[:2], views[2:]):
                self.assertEqual(one["code_indices"], [slot])
                self.assertEqual(two["code_indices"], [slot, slot+1])
                self.assertEqual(one["label"].replace(" ", ""), two["label"].replace(" ", ""))
                self.assertEqual(one["baseline"], two["baseline"])
                lo, _, hi, _ = one["words"][slot]["box"]
                self.assertEqual(two["words"][slot]["box"][0], lo)
                self.assertEqual(two["words"][slot+1]["box"][2], hi)
                x, _, y, _ = ImageChops.difference(a, b).getbbox()
                self.assertTrue(lo <= x < y <= hi)
            gaps = study.code_gaps(row, piece)
            self.assertEqual(gaps["compact_two"][slot+5], gaps["tracked_one"][slot+5])

    def test_plain_rule_and_page_order(self):
        row = dict(ordinary(), dimensions=(960, 108), order=["negative", "mixed", "bn", "target", "amount", "en"])
        blanks = [next(study.render(dict(row, ruled=flag), {"kind": "negative"}, "dev")) for flag in (False, True)]
        self.assertEqual([ref["words"] for _, ref in blanks], [[], []])
        self.assertIsNotNone(ImageChops.difference(blanks[0][0], blanks[1][0]).getbbox())
        image, ref = next(study.render(row, row, "dev"))
        bands = {(kind, "compact"): (image, dict(ref, id=kind)) for kind in k.KINDS}
        bands["negative", "negative"] = blanks[0][0], dict(blanks[0][1], id="empty")
        bands["target", "compact_two"] = image, dict(ref, id="code")
        page = study.page_map(row, bands, "compact", "compact_two")
        self.assertEqual(page["lines"][3]["id"], "code")
        self.assertEqual(page["lines"][1]["words"][0]["box"][1], ref["words"][0]["box"][1]+108)
        self.assertEqual(page["pixel_sha256"], sha256(blanks[0][0].tobytes()+image.tobytes()*5).hexdigest())

    def test_clipping_duplicate_and_replay(self):
        patch_image = Image.new("L", (3, 4), 20)
        self.assertRaises(ValueError, study.compose, patch_image, [(patch_image, 0)]*2, [1])
        used = k.inventories()
        study.identify(patch_image, defaultdict(set), used)
        self.assertRaises(ValueError, study.identify, patch_image, defaultdict(set), used)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"stage"
            out = study.Storage(root, "inputs", False)
            out.save("inputs/trial", b"paired")
            self.assertRaises(FileExistsError, study.Storage, root, "inputs", False)
            replay = study.Storage(root, "inputs", True)
            self.assertRaises(ValueError, replay.save, "inputs/trial", b"changed")
            replay.save("inputs/trial", b"paired")
            replay.finish()


if __name__ == "__main__":
    unittest.main()
