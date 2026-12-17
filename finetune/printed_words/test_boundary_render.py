import unittest

from PIL import ImageChops

import boundary_render as br


def sample(words=("অক্ষর", "SALES", "০১৫"), key="test"):
    return br.cw.Group("dev", key, words, "Sans", "crossed")


class TestBoundaryRender(unittest.TestCase):
    def test_background_pairs_have_same_glyph_ink(self):
        seen = {}
        for image, row in br.variants(sample()):
            background, style = br.paper(image.size, row["group"], row["texture"])
            self.assertEqual(style, row["paper"])
            br.verify(image, row["words"], background)
            delta = ImageChops.difference(image, background)
            for i, word in enumerate(row["words"]):
                shape = delta.crop(word["box"])
                signature = (shape.size, shape.tobytes())
                self.assertEqual(seen.setdefault((i, row["tone"]), signature), signature)
        self.assertEqual(len(seen), 6)

    def test_only_gaps_move(self):
        _, views = br.layouts(sample())
        (w, h), v = views["regular"]
        (wn, hn), n = views["narrow"]
        self.assertGreater(w, wn)
        self.assertEqual(h, hn)
        for i, ((left, x, y), (right, a, b)) in enumerate(zip(v, n, strict=True)):
            self.assertEqual(y, b)
            self.assertEqual(x == a, i == 0)
            self.assertIs(left, right)

    def test_count_and_contrast(self):
        for words, count in (((), 2), (("Test",), 4), (("চাল", "৫০০"), 8)):
            rows = list(br.variants(sample(words)))
            self.assertEqual(len(rows), count)
            self.assertEqual(len({img.tobytes() for img, _ in rows}), count)
            for image, row in rows:
                self.assertEqual(len(row["words"]), len(words))
                self.assertEqual(row["blank"], not words)
                self.assertEqual(row["label"], " ".join(words))
                if not words:
                    self.assertEqual(row["tone"], "none")
                elif row["tone"] == "weak":
                    self.assertTrue(29 <= row["ink"] <= 56)
                else:
                    self.assertTrue(127 <= row["ink"] <= 152)

    def test_unassigned_pixel_rejected(self):
        image, row = next(br.variants(sample()))
        bg, _ = br.paper(image.size, row["group"], row["texture"])
        image.putpixel((0, 0), 1)
        with self.assertRaisesRegex(ValueError, "Unassigned"):
            br.verify(image, row["words"], bg)
        with self.assertRaisesRegex(ValueError, "Invalid rectangle"):
            br.verify(image, row["words"][::-1], bg)

    def test_balanced_splits_and_hash_guards(self):
        guard = br.cw.Guard(set(), set(), set())
        families = []
        for split in br.LENGTHS:
            rows = list(br.plans(split, 16, guard, set()))
            self.assertEqual(rows, list(br.plans(split, 16, guard, set())))
            self.assertEqual([len(row.tokens) for row in rows], [n for n in range(8) for _ in range(16)])
            keys = {br.cw.family(token) for group in rows for token in group.tokens}
            self.assertEqual(len(keys), 28 * 16)
            blocked = next(iter(keys))
            self.assertNotIn(blocked, {br.cw.family(t) for g in br.plans(split, 16, guard, {blocked})
                                       for t in g.tokens})
            families.append(keys)
        self.assertTrue(families[0].isdisjoint(families[1]))

    def test_line_exclusions(self):
        guard = br.cw.Guard(set(), set(), set())
        word = list(br.plans("dev", 1, guard, set()))[1].tokens[0]
        guard.lines.add(br.cw.digest(word))
        self.assertNotEqual(list(br.plans("dev", 1, guard, set()))[1].tokens[0], word)
        with self.assertRaises(ValueError):
            list(br.plans("training", 1, guard, set()))

    def test_styles(self):
        styles = set()
        for i in range(100):
            bg, style = br.paper((128, 52), str(i), "marked")
            self.assertNotEqual(*bg.getextrema())
            styles.add(style)
        self.assertEqual(styles, {"dust", "rule", "crease", "frame"})


if __name__ == "__main__":
    unittest.main()
