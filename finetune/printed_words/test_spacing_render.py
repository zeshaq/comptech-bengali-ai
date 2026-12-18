"""Synthetic checks only. No access to prior data, predictions or scoring."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import ImageChops

import spacing_render as sr


def sample(words=("কক্ষ", "Receipt", "০১৫", "FIELD", "0005")):
    return sr.Group("test", words, "Sans", "weak" if words else "none", "rule")


def empty_guard():
    return sr.cw.Guard(set(), set(), set())


class TestSpacing(unittest.TestCase):
    def test_balanced_groups_and_family_guards(self):
        previous = set()
        for split in sr.SPLITS:
            groups = list(sr.plans(split, empty_guard(), set()))
            self.assertEqual(groups, list(sr.plans(split, empty_guard(), set())))
            self.assertEqual(len({g.group for g in groups}), 768)
            words = [w for g in groups for w in g.tokens]
            keys = set(map(sr.family, words))
            self.assertEqual(len(keys), 2688)
            self.assertFalse(previous & keys)
            previous.update(keys)
            for length in range(1, 8):
                members = [g for g in groups if len(g.tokens) == length]
                self.assertEqual(Counter(g.tone for g in members), {t: 32 for t in sr.TONES})
                for tone in sr.TONES:
                    part = [g for g in members if g.tone == tone]
                    self.assertEqual(Counter(g.face for g in part), {f: 8 for f in sr.cw.FACES})
                    self.assertEqual(Counter(g.mark for g in part), {m: 8 for m in sr.MARKS})
            self.assertTrue(all(any(sr.cw.core(w).startswith(c) for w in words) for c in "০0"))
            self.assertEqual(sum(len({sr.render.language(t) for t in g.tokens}) == 2 for g in groups), 288)

    def test_denied_spelling_and_label(self):
        self.assertEqual(sr.family("#০০১২৩"), sr.family("123"))
        self.assertEqual(sr.family("(Case)"), sr.family("case"))
        split = "fit"
        a, b, c = [g for g in sr.plans(split, empty_guard(), set()) if len(g.tokens) == 2][:3]
        forbid = sr.cw.digest(" ".join(c.tokens))
        guard = sr.cw.Guard({sr.cw.digest(sr.cw.core(a.tokens[0]))}, set(), {forbid})
        result = list(sr.plans(split, guard, {sr.family(b.tokens[0])}))
        self.assertNotIn(forbid, {sr.cw.digest(" ".join(g.tokens)) for g in result})
        self.assertNotIn(sr.family(b.tokens[0]), {sr.family(t) for g in result for t in g.tokens})
        self.assertNotIn(a.tokens[0], {t for g in result for t in g.tokens})
        with self.assertRaisesRegex(ValueError, "split"):
            list(sr.plans("bad", guard, set()))

    def test_identical_masks_and_exact_pixel_extent(self):
        for tone in sr.TONES:
            for style in sr.MARKS:
                group = replace(sample(), tone=tone, mark=style)
                seen, by_name, sizes = {}, {}, set()
                for image, row in sr.variants(group):
                    background = sr.paper(image.size, group.group, row["paper"])
                    sr.br.verify(image, row["words"], background)
                    sizes.add(image.size)
                    delta = ImageChops.difference(image, background)
                    for i, word in enumerate(row["words"]):
                        shape = delta.crop(word["box"])
                        ink = shape.size, shape.tobytes(), word["box"][1]
                        self.assertEqual(seen.setdefault(i, ink), ink)
                    boxes = [w["box"] for w in row["words"]]
                    self.assertEqual(by_name.setdefault(row["spacing"], boxes), boxes)
                self.assertEqual(len(sizes), 1)
                self.assertEqual(len(by_name), 4)
                self.assertEqual(by_name["middle"][::4], by_name["uneven"][::4])
                self.assertNotEqual(by_name["middle"], by_name["uneven"])

    def test_gap_ordering_and_equal_width(self):
        rng = random.Random(57)
        for size in sr.cr.SIZES:
            for length in range(2, 8):
                for _ in range(30):
                    view = sr.spacings(rng, size, length)
                    narrow, middle, regular = (view[k] for k in ("narrow", "middle", "regular"))
                    self.assertTrue(all(0 < a < b < c for a, b, c in zip(narrow, middle, regular)))
                    if length == 2:
                        self.assertNotIn("uneven", view)
                    else:
                        uneven = view["uneven"]
                        self.assertEqual(sum(middle), sum(uneven))
                        self.assertTrue(any(a == b for a, b in zip(narrow, uneven)))
                        self.assertTrue(any(a == b for a, b in zip(regular, uneven)))

    def test_blanks_single_and_two_word_controls(self):
        blank = list(sr.variants(sample(())))
        self.assertEqual(len(blank), 2)
        (plain, a), (ruled, b) = blank
        self.assertEqual(a["words"], [])
        self.assertTrue(a["blank"] and b["blank"])
        self.assertEqual(b["paper"], "rule")
        self.assertEqual(plain.size, ruled.size)
        self.assertEqual(len(plain.getcolors()), 1)
        self.assertTrue(ruled.getextrema()[0] < 170)
        for tokens, count in ((("Test",), 2), (("দাম", "৳১৫"), 6), (sample().tokens, 8)):
            views = list(sr.variants(sample(tokens)))
            self.assertEqual(len(views), count)
            self.assertEqual(len({im.tobytes() for im, _ in views}), count)

    def test_blind_stage_and_duplicate_detection(self):
        # One balanced block per length, including all four faces.
        guard = empty_guard()
        with TemporaryDirectory() as tmp, patch.object(sr, "PER_LENGTH", 16):
            base = Path(tmp)
            shapers = {name: sr.sy.Shaper(name) for name in sr.cw.FACES}
            images = set()
            stats, families = sr.stage(base / "one", "fit", guard, set(), shapers, images, set())
            self.assertEqual((stats["images"], stats["words"], len(families)), (800, 3424, 448))
            refs, blind = ([json.loads(s) for s in (f / "manifest.jsonl").read_bytes().splitlines()]
                           for f in (base / "one", base / "one/inputs"))
            self.assertEqual(len(refs), 800)
            self.assertEqual(len({r["id"] for r in blind}), len(blind))
            for ref, item in zip(refs, blind, strict=True):
                self.assertEqual(set(item), {"id", "img", "width", "height", "image_sha256"})
                self.assertEqual({k: ref[k] for k in item}, item)
                self.assertEqual(item["id"], sr.render.digest(base / "one/inputs" / item["img"]))
            with self.assertRaisesRegex(ValueError, "Repeated image"):
                sr.stage(base / "two", "fit", guard, set(), shapers, images, set())
            with self.assertRaisesRegex(ValueError, "private storage"):
                sr.prepare(base / "one", base)


if __name__ == "__main__":
    unittest.main()
