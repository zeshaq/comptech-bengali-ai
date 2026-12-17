"""Synthetic tests for the confidence pools. No private files or model calls."""
from collections import Counter, defaultdict
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import unittest

from PIL import Image, ImageChops, features

import confidence_render as c
import confidence_words as w


def fake():
    return w.Guard(set(), set(), set())


class Plans(unittest.TestCase):
    def test_disjoint_components_and_balanced_groups(self):
        components = [{x for lang in w.FIRST for role in (w.FIRST, w.LAST)
                       for x in w.deck(role, lang, split)} for split in w.SPLITS]
        self.assertFalse(components[0] & components[1])
        ids, families = set(), set()
        for split, examples in w.plans(fake()).items():
            cells = Counter()
            for g in examples:
                self.assertEqual(g.split, split)
                self.assertNotIn(g.group, ids)
                ids.add(g.group)
                cells[len(g.tokens), g.face, g.stress_kind] += 1
                for token in g.tokens:
                    self.assertEqual(token, w.vocab.nfc(token))
                    self.assertTrue(set(token) <= set(w.vocab.ALPHABET))
                    self.assertTrue(token and not any(x.isspace() for x in token))
                    self.assertNotIn(w.family(token), families)
                    families.add(w.family(token))
            self.assertEqual(len(cells), 8 * 4 * 4)
            self.assertEqual(set(cells.values()), {16})
        self.assertEqual(len(ids), 4096)
        self.assertEqual(len(families), 14336)

    def test_guarded_tokens_and_aliases(self):
        self.assertEqual(w.family("(Skybay)"), w.family("SKYBAY!"))
        self.assertEqual(w.family("০,১২৩.৪৫%"), w.family("#12345"))
        first = w.plans(fake(), 4)["fit"]
        samples = [token for g in first for token in g.tokens]
        guard = fake()
        guard.words.update(w.digest(w.core(t)) for t in samples[::2])
        guard.words.update(w.digest(t) for t in samples[1::2])
        for split in w.plans(guard, 4).values():
            for g in split:
                for t in g.tokens:
                    self.assertFalse(guard.words & {w.digest(v) for v in w.variants(t)})
        multi = next(g for g in first if len(g.tokens) == 3)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            w.plans(w.Guard(set(), set(), {w.digest(" ".join(multi.tokens))}), 4)

    def test_digest_pins_and_private_destination(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            words, images, labels = (d / f"{key}.sha256" for key in ("words", "images", "labels"))
            for n, path in enumerate((words, images, labels)):
                path.write_text(w.digest(str(n)) + "\n")
            manifest = d / "train"
            manifest.write_text(json.dumps(dict(label="(AB)", image_sha256="a" * 64)) + "\n")
            with self.assertRaisesRegex(ValueError, "Missing frozen"):
                w.guards(d, manifest, d)
            with patch.multiple(w.sy, DENY_WORDS=c.render.digest(words), DENY_IMAGES=c.render.digest(images)), \
                    patch.multiple(w, BLIND_IMAGES=c.render.digest(images), BLIND_LABELS=c.render.digest(labels),
                                   SUPPLEMENT=c.render.digest(manifest)):
                guard = w.guards(d, manifest, d)
                self.assertTrue({w.digest("(AB)"), w.digest("AB")} <= guard.words)
                self.assertIn("a"*64, guard.images)
                self.assertEqual(guard.lines, {w.digest("2")})
                manifest.write_text("changed")
                with self.assertRaisesRegex(ValueError, "supplemental"):
                    w.guards(d, manifest, d)
                labels.write_text("not a digest")
                with self.assertRaisesRegex(ValueError, "exclusion"):
                    w.guards(d, manifest, d)
            with self.assertRaisesRegex(ValueError, "fresh"):
                c.prepare(d, d, d, d)
            (d / ".git").mkdir()
            with self.assertRaisesRegex(ValueError, "outside Git"):
                c.prepare(d / "stage", d, d, d)


def available():
    if not features.check("raqm") or not find_spec("gi") or not all(p.exists() for p, _ in c.FONTS.values()):
        return False
    import gi
    try:
        gi.require_version("HarfBuzz", "0.0")
    except ValueError:
        return False
    return True


@unittest.skipUnless(available(), "local RAQM, HarfBuzz GI and Noto required")
class Drawing(unittest.TestCase):
    def test_pair_and_bad_ink(self):
        for style in w.STRESS:
            group = w.Group("fit", w.digest(style), ("প্রান্ত", "Trial", "০০৭"), "Serif-Bold", style)
            a, b = c.pair(group)
            self.assertEqual([x[2]["condition"] for x in (a, b)], ["clean", "stress"])
            self.assertEqual(a[2]["size"], b[2]["size"])
            for image, words, meta in (a, b):
                self.assertEqual([x["text"] for x in words], list(group.tokens))
                self.assertEqual(meta["group"], group.group)
                row = dict(meta, words=words)
                c.verify_ink(image, row)
                altered = image.copy()
                altered.putpixel((1, 1), 0)
                with self.assertRaises(ValueError):
                    c.verify_ink(altered, row)
                words[0]["box"][2] -= 1
                with self.assertRaises(ValueError):
                    c.verify_ink(image, row)

    def test_blind_records_and_reproducibility(self):
        examples = w.plans(fake(), 16)["fit"][::3]
        shapers = {name: c.sy.Shaper(name) for name in w.FACES}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dst = root / "fit"
            second = root / "repeat"
            second.mkdir()
            report, _ = c.stage(dst, examples, fake(), set(), set(), shapers)
            replay, _ = c.stage(second / "fit", examples, fake(), set(), set(), shapers)
            self.assertEqual(report, replay)
            references = list(map(json.loads, (dst / "manifest.jsonl").read_bytes().splitlines()))
            blind = list(map(json.loads, (dst / "inputs/manifest.jsonl").read_bytes().splitlines()))
            by_group, seen = defaultdict(list), set()
            for item, row in zip(blind, references, strict=True):
                key = item["id"]
                self.assertEqual(item, dict(id=key, img=key + ".png", image_sha256=key,
                                            width=row["width"], height=row["height"]))
                self.assertTrue(item.items() <= row.items())
                self.assertNotIn(key, seen)
                seen.add(key)
                self.assertIs(row["blank"], not row["words"])
                self.assertEqual(row["label"], " ".join(x["text"] for x in row["words"]))
                by_group[row["group"]].append(row)
                path = dst / "inputs" / item["img"]
                self.assertEqual(c.render.digest(path), key)
                with Image.open(path) as image:
                    self.assertEqual(image.mode, "L")
                    self.assertEqual(image.size, (item["width"], item["height"]))
                    bg, _ = c.paper(image.size, row["group"], row["condition"])
                    diff = ImageChops.difference(image, bg)
                    for word in row["words"]:
                        x, y, u, v = word["box"]
                        strip = diff.crop((x, 0, u, image.height))
                        self.assertEqual(strip.getbbox(), (0, y, u-x, v))
                        diff.paste(0, word["box"])
                    self.assertIsNone(diff.getbbox())
            self.assertEqual(len(by_group), len(examples))
            self.assertEqual(len(seen), 2 * len(examples))
            for a, b in by_group.values():
                self.assertEqual({a["condition"], b["condition"]}, {"clean", "stress"})
                for field in ("label", "stress_kind", "face", "size"):
                    self.assertEqual(a[field], b[field])
            with self.assertRaisesRegex(ValueError, "Repeated image"):
                c.stage(root / "blocked", examples, w.Guard(set(), seen, set()), set(), set(), shapers)


if __name__ == "__main__":
    unittest.main()
