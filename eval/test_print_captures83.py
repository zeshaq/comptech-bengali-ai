"""Original synthetic examples only. No historical datasets, digest lists, detector or model."""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from random import Random
import re
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageChops

if __package__:
    from . import print_captures83 as panel
else:
    import print_captures83 as panel


def source(kind, **factors):
    base = next(r for r in panel.design() if r["kind"] == kind)
    base.update(factors)
    return dict(base, texts=list(panel.propose(base, Random(413))), attempts=1)


class Design(unittest.TestCase):
    def test_source_grid_and_orthogonal_alternation(self):
        rows = panel.design()
        self.assertEqual(rows, panel.design())
        self.assertEqual(len({r["group"] for r in rows}), 2560)
        singles = [r for r in rows if r["kind"] == "single"]
        self.assertEqual(len(singles), 2304)
        cells = defaultdict(list)
        for r in singles:
            cells[r["face"], r["size"], r["contrast"], r["script"], r["format"]].append(r)
        self.assertEqual(len(cells), 192)
        for group in cells.values():
            self.assertEqual(Counter(r["length"] for r in group), {n: 3 for n in range(7, 11)})
            self.assertEqual(sum(r["leading"] for r in group), 6)
            if group[0]["script"] == "alternating":
                starts = Counter((r["first"], r["leading"]) for r in group)
                self.assertEqual(starts, {k: 3 for k in product(("ascii", "bengali"), (False, True))})
        fake = [dict(r, texts=list(panel.propose(r, Random(r["group"]))), attempts=1) for r in rows]
        counts = panel.coverage(fake)
        self.assertEqual((counts["values"], counts["pair"], counts["blank"]), (2688, 192, 64))
        self.assertRaises(ValueError, panel.coverage, fake[:-1])

    def test_indian_grouping_and_script_across_punctuation(self):
        self.assertEqual(panel.amount("0123456", "grouped", "ascii", False), "৳01,234.56")
        self.assertEqual(panel.amount("12345678", "grouped", "bengali", False), "৳১,২৩,৪৫৬.৭৮")
        self.assertEqual(panel.amount("012345678", "grouped", "bengali", False), "৳০১,২৩,৪৫৬.৭৮")
        self.assertEqual(panel.amount("1234567890", "grouped", "ascii", True), "৳1,২3,৪5,৬7৮.9০")
        self.assertEqual(panel.amount("1234567890", "bare", "bengali", True), "১2৩4৫6৭8.৯0")
        for n in (6, 11):
            self.assertRaises(ValueError, panel.amount, "1"*n, "bare", "ascii", False)

    def test_pair_protection_is_atomic_and_guards_unions(self):
        spec = source("pair", first="bengali", script="alternating", leading=True)
        rng = Random(456)
        pool = defaultdict(set)
        used = panel.panel.k.inventories()
        for _ in range(5000):
            labels = list(panel.propose(spec, rng))
            if panel.reserve(labels, pool, used):
                break
        else:
            self.fail("Did not generate a synthetic in-band pair")
        values = ["".join(str(int(c)) for c in t if c.isdecimal()) for t in labels]
        raw = [*values, "".join(values)]
        digest = lambda s: sha256(s.encode()).hexdigest()
        self.assertEqual(used["values"], {digest(v) for s in raw for v in (s, s.lstrip("0"))})
        self.assertTrue(all(128 <= int(v[:2], 16) < 240 for v in used["values"]))
        self.assertEqual(used["aliases"], {digest(s.lstrip("0").zfill(n))
                                           for s in raw for n in range(len(s.lstrip("0")), 25)})
        self.assertFalse(panel.reserve(labels, pool, used))
        fresh = panel.panel.k.inventories()
        self.assertFalse(panel.reserve([labels[0], labels[0]], pool, fresh))
        self.assertTrue(all(not keys for keys in fresh.values()))
        for s in raw:
            for name, variant in (("values", s.lstrip("0")), ("aliases", s.zfill(24)),
                                  ("families", "#"+s.lstrip("0")), ("words", s.zfill(12)),
                                  ("labels", s.zfill(24).translate(panel.t.cw.TO_BN))):
                blocked, fresh = defaultdict(set), panel.panel.k.inventories()
                blocked[name].add(digest(variant))
                self.assertFalse(panel.reserve(labels, blocked, fresh))
                self.assertTrue(all(not keys for keys in fresh.values()))
        for form in (labels[-1], " ".join(labels), "".join(labels)):
            self.assertFalse(panel.reserve(labels, defaultdict(set, labels={digest(form)}),
                                           panel.panel.k.inventories()))

    def test_reject_wrong_value_band_on_either_spelling(self):
        candidates = {}
        for j in range(100000, 100250):
            raw = "0"+str(j)
            band = tuple(128 <= sha256(x.encode()).digest()[0] < 240 for x in (raw, str(j)))
            candidates[band] = raw
        for band in ((True, False), (False, True), (False, False)):
            text = panel.amount(candidates[band], "grouped", "bengali", True)
            self.assertFalse(panel.reserve([text], defaultdict(set), panel.panel.k.inventories()))


class Pixels(unittest.TestCase):
    def test_owner_only_and_external_pin_before_parsing(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/"artifacts"
            store = panel.panel.old.Storage(folder, "inputs", False)
            pin = store.save("summary.json", b"not a reviewed receipt")
            path = folder/"summary.json"
            with self.assertRaisesRegex(ValueError, "Wrong capture receipt"):
                panel.load(folder, "0"*64)
            path.chmod(0o644)
            with self.assertRaisesRegex(ValueError, "owner-only"):
                panel.load(folder, pin)
            path.chmod(0o600)
            (folder/"other").mkdir()
            with self.assertRaisesRegex(ValueError, "Unexpected artifact"):
                panel.check_tree(folder, [])

    def test_every_face_has_taka_and_exact_visual_contrast(self):
        self.assertEqual(len(panel.fonts()), 8)
        for face, size, contrast in product(panel.FACES, panel.SIZES, panel.CONTRASTS):
            item = source("single", face=face, size=size, contrast=contrast, script="alternating",
                          first="bengali", format="grouped", leading=True, length=10)
            bg, image, words = panel.render(item)
            mask = ImageChops.difference(bg, image)
            self.assertEqual(mask.getextrema(), (0, contrast))
            self.assertEqual(list(mask.getbbox()), words[0]["box"])
            self.assertTrue(re.fullmatch(r"৳[0-9০-৯,]+\.[0-9০-৯]{2}", words[0]["text"]))

    def test_two_separated_masks_and_clear_margins(self):
        row = source("pair", size=33, face="Serif-Bold", contrast=104,
                     first="bengali", script="bengali", length=10)
        bg, image, words = panel.render(row)
        self.assertEqual(len(words), 2)
        self.assertGreaterEqual(words[1]["box"][0]-words[0]["box"][2], 26)
        delta = ImageChops.difference(bg, image)
        for word in words:
            x, y, u, v = word["box"]
            self.assertGreaterEqual(min(x, y, 512-u, 80-v), 10)
            self.assertEqual(delta.crop(word["box"]).getbbox(), (0, 0, u-x, v-y))
            delta.paste(0, word["box"])
        self.assertIsNone(delta.getbbox())
        self.assertRaises(ValueError, panel.render, dict(row, texts=row["texts"]*3))

    def test_direct_jpeg_decodes_and_blank_source(self):
        for kind in ("single", "pair", "blank"):
            row = source(kind)
            bg, image, words = panel.render(row)
            self.assertEqual(bool(words), kind != "blank")
            self.assertEqual(bg.tobytes() == image.tobytes(), kind == "blank")
            views = list(panel.captures(image))
            self.assertEqual([r[0] for r in views], ["original", "jpeg78", "jpeg48"])
            self.assertIsNone(views[0][2])
            self.assertEqual(len({im.tobytes() for _, im, _ in views}), 3)
            for q, (_, decoded, pin) in zip((78, 48), views[1:], strict=True):
                buf = BytesIO()
                image.save(buf, format="JPEG", quality=q)
                self.assertEqual(sha256(buf.getvalue()).hexdigest(), pin)
                self.assertEqual(Image.open(buf).tobytes(), decoded.tobytes())
                self.assertEqual((decoded.mode, decoded.size, decoded.info), ("L", (512, 80), {}))

    def test_blind_identity_and_pixels_and_ink_exclusions(self):
        class Memory:
            def save(self, name, raw):
                digest = sha256(raw).hexdigest()
                if name != "inputs/"+digest+".png":
                    raise AssertionError("Unexpected file name")
                return digest

        sources = [source(kind) for kind in ("pair", "single", "blank")]
        pool, used = defaultdict(set), defaultdict(set)
        refs, hashes = panel.draw(Memory(), sources, pool, used)
        self.assertEqual([r["id"] for r in refs], sorted(used["images"]))
        self.assertEqual((len(used["pixels"]), len(used["ink"]), len(used["compact_ink"])), (9, 2, 2))
        for row in hashes:
            obs = [r for r in refs if r["group"] == row["group"]]
            self.assertEqual(len(obs), 3)
            self.assertTrue(all(r["words"] == obs[0]["words"] for r in obs))
            for ref in obs:
                self.assertEqual(ref["image_sha256"], row["captures"][ref["capture"]]["png"])
                self.assertEqual(ref["img"], ref["image_sha256"]+".png")
                self.assertEqual(ref.keys(), {*panel.ink.KEYS, *panel.FACTORS, "kind", "group", "capture", "words"})
        for name in ("images", "pixels", "ink", "compact_ink"):
            blocked = defaultdict(set, {name: deepcopy(used[name])})
            self.assertRaises(ValueError, panel.draw, Memory(), sources, blocked, defaultdict(set))


if __name__ == "__main__":
    unittest.main()
