"""Study 100 generator tests. Invented examples and simulated hash lists only."""
from collections import Counter, defaultdict
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from random import Random
from string import ascii_letters
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

if __package__:
    from . import print_panel100 as m
else:
    import print_panel100 as m


def toy(row, split):
    rng = Random(row["group"]+"/toy")
    for i in range(m.LIMIT):
        words = m.proposal(row, split, rng)
        if words is not None:
            return dict(row, texts=words, attempts=i+1)
    raise AssertionError("Toy sampling exhausted")


def fake_history(n):
    pins = {f"prior/{j}.sha256": m.key(str(j)) for j in range(n)}
    lists = {name: ("crops" if j < 11 else "images", {value}) for j, (name, value) in enumerate(pins.items())}
    return defaultdict(set), lists, pins


def singles(split):
    return [r for r in m.design(split) if r["kind"] == "single"]


class Assignments(unittest.TestCase):
    def test_grid_rotations(self):
        groups = set()
        for split, total in (("train", 12288), ("fit", 1024), ("dev", 1024)):
            rows = singles(split)
            self.assertEqual(len(rows), total)
            groups.update(r["group"] for r in rows)
            tally = Counter(r["letter"] for r in rows)
            self.assertEqual(tally.keys(), set(ascii_letters))
            self.assertEqual(set(tally.values()), {total//52, total//52+1})
            self.assertEqual(sum(r["letter"].isupper() for r in rows), total//2)
            slots = Counter("first" if r["slot"] == 0 else "last"
                            if r["slot"] == r["length"]-1 else "interior" for r in rows)
            self.assertEqual(slots, {"first": (total+2)//3, "last": total//3, "interior": total//3})
            self.assertEqual(Counter(r["length"] for r in rows), {8: total//3, 10: (total+2)//3, 12: total//3})
            grid = defaultdict(list)
            for r in rows:
                grid[tuple(r[k] for k in m.FACTORS[:6])].append(r)
            self.assertEqual(grid.keys(), set(m.cells(split)))
            for cell, members in grid.items():
                count = 12 if split == "train" else 2
                self.assertEqual(len(members), count)
                if cell[3] in ("block", "alternating"):
                    self.assertEqual(Counter(r["first"] for r in members),
                                     {"ascii": count//2, "bengali": count//2})
                if split == "train":
                    for length in (8, 10, 12):
                        self.assertEqual(Counter(r["quality"] for r in members if r["length"] == length),
                                         {None: 2, 52: 1, 82: 1})
                else:
                    self.assertEqual(len({r["length"] for r in members}), 2)
                    self.assertFalse(any("quality" in r for r in members))
        self.assertEqual(len(groups), 14336)
        self.assertEqual(m.SIZES["fit"], (18, 22, 26, 32))
        self.assertEqual(m.CONTRASTS["fit"], (110, 195))

    def test_development_control_inventory(self):
        controls = [r for r in m.design("dev") if r["kind"] != "single"]
        self.assertEqual(Counter(r["kind"] for r in controls),
                         dict(code=384, pair=128, en=192, bn=192, blank=64))
        codes = [r for r in controls if r["kind"] == "code"]
        self.assertEqual(sum(r["slots"][0]+1 == r["slots"][1] for r in codes), 128)
        self.assertEqual(Counter(tuple(c.isupper() for c in r["letters"]) for r in codes),
                         {k: 96 for k in product((True, False), repeat=2)})
        self.assertEqual(set("".join(r["letters"] for r in codes)), set(ascii_letters))
        self.assertEqual(Counter(r["length"] for r in codes), {10: 192, 12: 192})

    def test_edit_already_spelled_digits(self):
        for digits in ("০1২3৪5৬7", "০১২৩4567", "০১২৩৪৫৬৭", "01234567"):
            for slot in range(len(digits)):
                text = m.old.amount(digits, "grouped")
                row = dict(kind="single", texts=[text], slot=slot, letter="J")
                actual = dict(m.views(row))
                self.assertEqual(actual, dict(amount=[text], digits=[digits],
                                               letter=[digits[:slot]+"J"+digits[slot+1:]]))


class Exclusions(unittest.TestCase):
    def test_only_twenty_more_lists(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, pins = fake_history(184)
            for s in ("train", "dev"):
                base = root/"panel96"/s
                base.mkdir(parents=True, mode=0o700)
                base.parent.chmod(0o700)
                for tag in m.INVENTORY:
                    part = base/(tag+".sha256")
                    part.write_text(m.key(s+tag)+"\n")
                    part.chmod(0o600)
                    pins[str(part.relative_to(root))] = m.ink.digest(part)
            with patch.object(m.prev, "history", side_effect=lambda lab: fake_history(184)), \
                    patch.object(m, "GUARD", m.key(m.t.render.encode(pins))):
                pool, lists, got = m.history(root)
                self.assertEqual(got, pins)
                self.assertEqual(len(pool["aliases"]), 2)
                self.assertEqual(Counter(m.prev.exposure(defaultdict(set), lists).values()), {0: 193, None: 11})
                part.write_text(m.key("drift")+"\n")
                self.assertRaisesRegex(ValueError, "Historical drift", m.history, root)

    def test_literal_stripped_and_band_boundaries(self):
        self.assertEqual(m.BANDS, dict(train=range(96), fit=range(96, 128), dev=range(128, 160)))
        for split, band in m.BANDS.items():
            for i in range(3000):
                raw = str(i).zfill(8)
                literal, stripped = (sha256(k.encode()).digest()[0] for k in (raw, str(i)))
                self.assertEqual(m.in_band(split, raw), literal in band and stripped in band)
                self.assertEqual(m.in_band(split, str(i)), stripped in band)

    def test_atomic_union_including_removed_leading_zero(self):
        for split in m.PLANS:
            for edge in (True, False):
                source = next(r for r in singles(split) if r["leading"] and (r["slot"] == 0) == edge
                              and r["script"] == "alternating")
                row = toy(source, split)
                used = defaultdict(set)
                self.assertTrue(m.reserve(row, split, defaultdict(set), used))
                copied = deepcopy(used)
                self.assertFalse(m.reserve(row, split, defaultdict(set), used))
                self.assertEqual(copied, used)
                words = {v: w[0] for v, w in m.views(row)}
                raw = {m.panel.k.digits(w) for w in words.values()}
                self.assertEqual(len(raw), 2)
                self.assertEqual(used["labels"], {m.key(w) for w in words.values()})
                self.assertEqual(used["values"], {m.key(s) for r in raw for s in (r, r.lstrip("0") or "0")})
                self.assertEqual(used["aliases"], {m.key(v) for r in raw for v in m.panel.k.aliases(r)})
                if edge:
                    self.assertEqual(len(used["families"]), 1)
                    self.assertEqual(len(used["values"]), 2)
                for variant in (words["letter"], words["letter"].swapcase()):
                    for table in (m.t.cw.TO_ASCII, m.t.cw.TO_BN):
                        self.assertIn(m.key(variant.translate(table)), used["words"])
                for name, keys in copied.items():
                    for h in keys:
                        pool, clean = defaultdict(set), defaultdict(set)
                        pool[name].add(h)
                        self.assertFalse(m.reserve(row, split, pool, clean))
                        self.assertFalse(any(clean.values()))
                for wrong in set(m.PLANS)-{split}:
                    self.assertFalse(m.reserve(row, wrong, defaultdict(set), defaultdict(set)))

    def test_pair_join_and_code_variants(self):
        rows = m.design("dev")
        for kind in ("pair", "code"):
            source = next(r for r in rows if r["kind"] == kind)
            row = toy(source, "dev")
            used = defaultdict(set)
            self.assertTrue(m.reserve(row, "dev", defaultdict(set), used))
            if kind == "pair":
                joined = "".join(row["texts"])
                self.assertIn(m.key(m.panel.k.digits(joined)), used["values"])
                self.assertIn(m.key(joined), used["words"])
                self.assertEqual(len(used["families"]), 3)
            else:
                for i in row["slots"]:
                    code, = row["texts"]
                    flipped = code[:i]+code[i].swapcase()+code[i+1:]
                    self.assertIn(m.key(flipped.translate(m.t.cw.TO_BN)), used["words"])


class Rendering(unittest.TestCase):
    def test_center_uses_advance_and_original_ink_placement(self):
        # Bengali neighbors isolate the Latin glyph in one language run.
        for face, slot, glyph in product(m.FACES, (0, 2, 7), ("I", "W", "j")):
            digits = "০১২৩৪৫৬৭"
            code = digits[:slot]+glyph+digits[slot+1:]
            row = dict(group=m.key(face+str(slot)+glyph), face=face, size=26, contrast=195,
                       texts=[code], slot=slot, letter=glyph)
            paper, original, (word,) = m.prior.render(row)
            actual = m.center_x(row, word)
            latin = m.prior.cr.font("en", face, 26)
            bangla = m.prior.cr.font("bn", face, 26)
            font, prefix, lang = (bangla, code[:slot], "bn") if slot else (latin, glyph, "en")
            mask, (x, _) = font.getmask2(prefix, mode="L", anchor="ls", language=lang)
            ink = np.array(mask).reshape(mask.size[::-1])
            trim = x+np.flatnonzero(np.max(ink, axis=0) >= 1)[0]
            start = word["box"][0]-int(trim)+round(bangla.getlength(code[:slot], language="bn"))
            expected = start+latin.getlength(glyph, language="en")/2
            self.assertIs(type(actual), float)
            self.assertEqual(actual, expected)
            self.assertEqual(original.size, paper.size)

    def test_anonymous_inputs_and_whole_view_replay(self):
        for split in m.PLANS:
            rows = [toy(next(r for r in singles(split) if r.get("quality") == q), split)
                    for q in ((52, None, 82) if split == "train" else (None,))]
            if split == "dev":
                rows.extend(toy(next(r for r in m.design(split) if r["kind"] == k), split)
                            for k in ("blank", "code", "pair"))
            with TemporaryDirectory() as tmp:
                root = Path(tmp)/split
                store = m.panel.old.Storage(root, "inputs", False)
                with patch.object(m.ink.Line, "observe", side_effect=AssertionError("Unexpected detector")):
                    refs, ledger = m.draw(store, rows, defaultdict(set), defaultdict(set), map)
                store.finish()
                blind = [{k: r[k] for k in m.ink.KEYS} for r in refs]
                self.assertEqual([b["id"] for b in blind], sorted({b["id"] for b in blind}))
                ledger = json.loads(json.dumps(ledger))
                m.align(root, rows, ledger, refs, blind)
                self.assertEqual(len(refs), {"train": 9, "fit": 6, "dev": 12}[split])
                self.assertEqual(sum("center_x" in r for r in refs), 3 if split == "train" else 0)
                for r in refs:
                    source = next(row for row in rows if row["group"] == r["group"])
                    words = dict(m.views(source))[r["view"]]
                    _, original, boxes = m.prior.render(dict(source, texts=words))
                    self.assertEqual(boxes, r["words"])
                    self.assertEqual("center_x" in r, split == "train" and r["view"] == "letter")
                    expected = original
                    if r["capture"] != "original":
                        quality = source.get("quality", 65)
                        self.assertEqual(r["capture"], f"jpeg{quality}")
                        stream = BytesIO()
                        original.save(stream, format="JPEG", quality=quality)
                        proof = next(e for e in ledger if (e["group"], e["view"]) == (r["group"], r["view"]))
                        self.assertEqual(proof["captures"][r["capture"]]["jpeg"],
                                         sha256(stream.getvalue()).hexdigest())
                        expected = Image.open(stream)
                    with Image.open(root/"inputs"/r["img"]) as actual:
                        self.assertEqual(actual.mode, "L")
                        self.assertEqual(actual.size, (512, 80))
                        self.assertEqual(actual.tobytes(), expected.tobytes())
                altered = deepcopy(refs)
                letter = next(r for r in altered if r["view"] == "letter")
                letter["center_x"] = letter.get("center_x", 0.)+1.
                self.assertRaises(ValueError, m.align, root, rows, ledger, altered, blind)
                self.assertRaises(ValueError, m.align, root, rows, ledger, refs, blind[::-1])
                self.assertRaises(ValueError, m.align, root, rows, ledger[1:], refs, blind)
                with (root/"inputs"/blind[0]["img"]).open("ab") as stream:
                    stream.write(b"x")
                self.assertRaises(ValueError, m.align, root, rows, ledger, refs, blind)

    def test_private_build_load_and_replay(self):
        # Exercise real PNGs, private storage and externally pinned loading on a tiny invented roster.
        rosters = {s: [toy(singles(s)[0], s)] for s in m.PLANS}
        plans = {s: sha256(m.t.encoded(rows)).hexdigest() for s, rows in rosters.items()}
        guard = m.key(m.t.render.encode(fake_history(204)[2]))
        def plan(split, pool):
            used = {k: set() for k in m.INVENTORY}
            for row in rosters[split]:
                m.prior.remember("groups", row["group"], pool, used)
                self.assertTrue(m.reserve(row, split, pool, used))
            return rosters[split], used

        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root, target = Path(tmp), Path(tmp)/"out"
            for name, replacement in dict(
                    history=lambda lab: fake_history(204), GUARD=guard, PLANS=plans, plan=plan,
                    coverage=lambda split, rows: {"views": 3},
                    inventories=lambda split, counts, used: {k: len(v) for k, v in used.items()},
                    COUNT=dict(train=3, fit=6, dev=6)).items():
                stack.enter_context(patch.object(m, name, replacement))
            report = m.make(root, target, workers=1)
            self.assertEqual(report, m.make(root, target, verify=True, workers=2))
            self.assertRaises(ValueError, m.make, root, target)
            for split, stats in report.items():
                path = target/split
                digest = stats["summary_sha256"]
                self.assertEqual(len(m.load(path, digest)), m.COUNT[split])
                self.assertRaises(ValueError, m.load, path, "0"*64)
                self.assertTrue(all(not p.stat().st_mode & 0o077 for p in path.rglob("*")))
            bad = target/"train"/"manifest.jsonl"
            bad.write_bytes(bad.read_bytes()+b"\n")
            self.assertRaises(ValueError, m.load, bad.parent, report["train"]["summary_sha256"])
            self.assertRaises(ValueError, m.make, root, target, True, 1)


if __name__ == "__main__":
    unittest.main()
