"""Invented sources and opaque placeholders only. No archived examples or model."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import print_panel91 as panel
else:
    import print_panel91 as panel


def dummy_sources(split):
    for spec in panel.design(split):
        face, size, paper, script = spec["cell"]
        pieces = []
        for kind, bits in spec["factors"].items():
            roles = ["heading", "modifier", "item"]
            if bits[1] or kind == "target":
                roles.append("compound")
            if bits[2] and kind == "mixed":
                roles.append("stock")
            if kind == "amount":
                roles.append("price" if bits[2] else "number")
            pieces.append(dict(kind=kind, roles=roles, tokens=roles.copy()))
        pieces[-1].update(slot=spec["slot"], pair=["07" if spec["leading"] else "7",
                           "7" if spec["mirror"] else "3"], script=panel.t.SCRIPTS[script])
        yield dict(group=spec["group"], face=panel.t.cw.FACES[face], size=panel.SIZES[size],
                   paper=panel.PAPER[paper], lines=pieces, order=[*panel.k.KINDS,"negative","target"],
                   ruled=bool((size ^ paper ^ (face >> 1)) & 1))


class Design(unittest.TestCase):
    def test_replicated_factorials_and_fresh_designs(self):
        seen, factor_orders = set(), set()
        for split, replicas in panel.REPEATS.items():
            data = panel.design(split)
            self.assertEqual(data, panel.design(split))
            self.assertEqual(len(data), 256*replicas)
            for index in range(replicas):
                cohort = data[256*index:256*(index+1)]
                self.assertEqual({e["cell"] for e in cohort}, set(product(range(4), repeat=4)))
                factor_orders.add(tuple(e["cell"] for e in cohort))
                for kind in (*panel.k.KINDS, "target"):
                    self.assertEqual(Counter(row["factors"][kind] for row in cohort),
                                     {bits: 16 for bits in product(range(2), repeat=4)})
                ids = {row["group"] for row in cohort}
                self.assertFalse(seen & ids)
                seen.update(ids)
        self.assertEqual((len(seen), len(factor_orders)), (2048, 8))
        self.assertEqual({s: (b.start, b.stop) for s, b in panel.BANDS.items()},
                         {"train": (0,96), "fit": (96,128), "dev": (128,160)})

    def test_balance_per_split(self):
        for split, copies in panel.REPEATS.items():
            rows = list(dummy_sources(split))
            c = panel.counts(rows, split)
            self.assertEqual([c["ordinary_lengths"][str(i)] for i in range(13,19)],
                             [copies*n for n in (8,40,80,80,40,8)])
            self.assertEqual(c["compound"], 768*copies)
            self.assertEqual(c["number"]+c["price"]+c["stock"], 384*copies)
            self.assertEqual(c["leading"], 128*copies)
            self.assertEqual(c["mirrored"], 32*copies)
            self.assertRaises(ValueError, panel.counts, rows[:-1], split)
            self.assertRaises(ValueError, panel.counts, list(reversed(rows)), split)
            rows[0]["lines"][0]["tokens"].pop()
            self.assertRaises(ValueError, panel.counts, rows, split)

    def test_dimensions(self):
        dims = panel.dimensions()
        self.assertEqual(dims, panel.dimensions())
        self.assertEqual(set(dims), set(product(range(1952,2049), range(105,127))))
        self.assertEqual(len(dims), 2134)
        self.assertLess(97*21, 2048)


class Vocabulary(unittest.TestCase):
    def test_same_ordinary_exception_and_fresh_compounds(self):
        for lang, extras in panel.NEW_SUFFIXES.items():
            self.assertEqual(len(set(extras.split())), 18)
            self.assertFalse(set(extras.split()) & set(panel.t.cw.LAST[lang].split()))
        pool = defaultdict(set)
        _, deck, ordinary = panel.lexical("dev", pool, {})
        self.assertTrue(ordinary["families"])
        familiar = panel.t.spacing.family(deck["modifier","bn"][0])
        compound = panel.t.spacing.family(deck["compound","bn"][0])
        pool["families"].update([familiar,compound])
        lists = {"panel89-dev/families.sha256": ("families", {familiar,compound})}
        draw, eligible, reuse = panel.lexical("dev", pool, lists)
        self.assertIn(familiar, reuse["families"])
        self.assertNotIn(familiar, draw["families"])
        self.assertIn(compound, draw["families"])
        self.assertNotIn(compound, {panel.t.spacing.family(w) for w in eligible["compound","bn"]})
        lists["spacing59-train/families.sha256"] = ("families",{familiar})
        draw, _, reuse = panel.lexical("dev", pool, lists)
        self.assertNotIn(familiar, reuse["families"])
        self.assertIn(familiar, draw["families"])

    def test_halves_union_padded_aliases_and_scripts(self):
        used_by_split = {}
        for split, band in panel.BANDS.items():
            used = panel.k.inventories()
            rng = Random("synthetic numeric guard "+split)
            pool = defaultdict(set)
            pair = panel.k.draw_number(rng, band, used["values"], pool, "code", "alternating", True)
            token = dict(kind="target", slot=0, pair=pair, tokens=[])
            panel.reserve(token, band, pool, used)
            self.assertEqual(len(used["labels"]), 2)
            self.assertEqual(len(used["families"]), 3)
            for text in (*pair, "".join(pair)):
                raw = panel.k.digits(text)
                for literal in (raw,raw.lstrip("0")):
                    digest = panel.key(literal)
                    self.assertIn(digest, used["values"])
                    self.assertIn(int(digest[:2],16), band)
                self.assertIn(panel.key(raw.zfill(24)), used["aliases"])
                self.assertFalse(panel.k.numeric_ok(text, pool, used["values"], band))
                blocked = defaultdict(set)
                blocked["labels"].add(panel.key(raw.zfill(24).translate(panel.t.cw.TO_BN)))
                self.assertFalse(panel.k.numeric_ok(text, blocked, set(), band))
            with self.assertRaises(ValueError):
                panel.reserve(token, band, pool, used)
            used_by_split[split] = used
        panel.disjoint(used_by_split)

    def test_all_inventory_intersections(self):
        for kind in panel.INVENTORY:
            a, b = ({k: set() for k in panel.INVENTORY} for _ in range(2))
            a[kind].add("overlap")
            b[kind].add("overlap")
            self.assertRaises(ValueError, panel.disjoint, {"a": a, "b": b})
        a, b = panel.k.inventories(), panel.k.inventories()
        a["aliases"].add("one")
        b["words"].add("one")
        self.assertRaisesRegex(ValueError, "spelling", panel.disjoint, {"a": a,"b": b})


class Security(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(TemporaryDirectory()))

    def test_exclusive_destination_and_workers(self):
        (self.temp/"existing").mkdir(mode=0o700)
        with self.assertRaisesRegex(ValueError, "new destination"):
            panel.make(self.temp, self.temp/"existing")
        for value in (0, 4, True, 1.0):
            with self.assertRaisesRegex(ValueError, "worker"):
                panel.make(self.temp, self.temp/"new", workers=value)
        (self.temp/"linked").symlink_to(self.temp)
        with self.assertRaisesRegex(ValueError, "Indirect"):
            panel.make(self.temp, self.temp/"linked"/"pack")
        with self.assertRaisesRegex(ValueError, "repository"):
            (self.temp/".git").mkdir()
            panel.make(self.temp, self.temp/"pack")

    def test_external_pin_before_json(self):
        (self.temp/"inputs").mkdir(mode=0o700)
        panel.t.sy.write(self.temp/"summary.json", b"invalid")
        self.assertRaisesRegex(ValueError, "pin", panel.load, self.temp, "0"*64)

    def test_historical_lists_only(self):
        fake = {*panel.k.PINS, *panel.prior.fields.EXTRA, "track52-dev-aliases.sha256"}
        for folder in ("type63-train", "type63b-train", "type63-dev"):
            fake.update(f"{folder}/{k}.sha256" for k in panel.prior.fields.inventory())
        for folder, tags in {**panel.previous.EXTRA, "panel89-dev":panel.INVENTORY}.items():
            fake.update(f"{folder}/{k}.sha256" for k in tags)
        self.assertEqual(len(fake), 148)
        digest = {}
        for name in fake:
            path = self.temp/name
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            buf = (panel.key(name)+"\n").encode()
            digest[name] = sha256(buf).hexdigest()
            panel.t.sy.write(path,buf)
        with patch.object(panel, "GUARD", panel.key(panel.t.render.encode(digest))):
            pool, lists, pins = panel.history(self.temp)
            self.assertEqual(pins, digest)
            self.assertEqual(set(lists), fake)
            self.assertEqual(len(pool["groups"]), 4)
            self.assertIn(panel.key("track52-dev-aliases.sha256"), pool["groups"])
            self.assertNotIn(panel.key("track52-dev-aliases.sha256"), pool["aliases"])
            path = self.temp/"panel89-dev"/"words.sha256"
            path.chmod(0o644)
            self.assertRaises(ValueError, panel.history, self.temp)
            path.chmod(0o600)
            link = self.temp/"other"
            link.hardlink_to(path)
            self.assertRaises(ValueError, panel.history, self.temp)
            link.unlink()
            path.write_bytes(b"a"*64+b"\n")
            self.assertRaisesRegex(ValueError, "inventory", panel.history, self.temp)

    def test_only_same_namespace_reusable_terms(self):
        for old in ("spacing59-train","spacing59-dev","panel78-dev","panel89-dev","amount86-train"):
            for tag in panel.INVENTORY:
                lists = {f"{old}/{tag}.sha256": (tag, {"id"})}
                for split in panel.REPEATS:
                    if old in panel.SHARED[split] and tag in ("families","words"):
                        self.assertEqual(sum(panel.exposure(split,{tag: {"id"}},lists).values()),1)
                    else:
                        self.assertRaisesRegex(ValueError, "overlap", panel.exposure,split,{tag: {"id"}},lists)


class Observations(unittest.TestCase):
    def test_foreground_is_descriptive_and_not_a_rejection_rule(self):
        refs = []
        for group in (0,1):
            for kind in (*panel.k.KINDS, "target"):
                refs.extend([dict(group=group, kind=kind, blank=False)]*4)
            refs.append(dict(group=group, kind="negative", blank=True, paper="rule" if group else "plain"))
        def run(_, stream):
            for i, (folder, ref) in enumerate(stream):
                if ref["blank"]:
                    yield i, None, "rule" if ref["paper"] == "rule" else None, 0, True
                else:
                    yield i, (i, (ref["group"],ref["kind"])), i, 0, False
        stats, controls = panel.measure(None, refs, panel.k.inventories(), {"crops":{"rule"}}, run)
        self.assertEqual((stats["positive_empty"],stats["negative_signal"]),(40,2))
        self.assertEqual(controls, {"rule"})
        self.assertRaisesRegex(ValueError, "Legacy crop", panel.measure,None,refs,panel.k.inventories(),{"crops":{"rule",2}},run)

    def test_positive_support_separates_spacing(self):
        a = np.full((17,21),234,np.uint8)
        fingerprints = []
        for offset in (0,2,4):
            b = a.copy()
            b[5:11,2:7] = 90
            b[6:11,10+offset:14+offset] = 120
            fingerprints.append(panel.prior.ink_keys(a,b))
        self.assertEqual(len(set(fingerprints)), 3)
        self.assertEqual(len({c for _, c in fingerprints}), 1)


class Packing(unittest.TestCase):
    @staticmethod
    def invented():
        samples = []
        for index in (0, 1):
            lines = []
            for j, kind in enumerate(panel.k.KINDS):
                short = kind == "bn" and index == 0
                words = ["Main", "New", "Tools", "Supplies"][:3 if short else 4]
                words[0] += chr(ord("A")+j+4*index)
                lines.append(dict(kind=kind,tokens=words,roles=["heading","modifier","item","compound"][:len(words)]))
            lines.append(dict(kind="target",tokens=["Check", "Code", "Box", "Order"],
                              roles=["heading","modifier","item","compound"],slot=2,script="ascii",
                              pair=["123456", "789012" if index else "654321"]))
            samples.append(dict(group=panel.key("toy"+str(index)), face="Sans", size=29, paper="strong",
                                ruled=bool(index), dimensions=(1980, 114+index), lines=lines,
                                order=[*panel.k.KINDS, "target", "negative"]))
        return samples

    def test_render_and_repeat_toy_panel(self):
        rows = self.invented()
        bg = np.asarray(panel.old.canvas(rows[-1],"negative")[0])
        pool = defaultdict(set, crops={panel.previous.uncut(bg)})
        destination = Path(self.enterContext(TemporaryDirectory()))/"fit"
        snapshots = []
        for verify in (False,True):
            store = panel.old.Storage(destination,"inputs",verify)
            used = dict(panel.k.inventories(),groups={r["group"] for r in rows})
            src = panel.t.encoded(rows)
            pin = store.save("sources.jsonl",src)
            with patch.dict(panel.PLANS, {"fit":pin}):
                files,stats = panel.stage(store,"fit",rows,used,pool,map)
            store.finish()
            snapshots.append((used,files,stats))
        self.assertEqual(snapshots[0],snapshots[1])
        self.assertEqual((stats["images"],stats["pages"],stats["words"],stats["placed_words"]),
                         (42,32,168,672))
        self.assertEqual((stats["rule_only"]["prior"],stats["uncut"]["controls"]),(1,1))
        self.assertFalse(used["crops"] & pool["crops"])
        items = panel.ink.manifest(destination/"inputs", stats["inputs_sha256"])
        self.assertTrue(all(set(r)==panel.ink.KEYS for r in items))
        self.assertEqual([r["id"] for r in items], sorted(used["images"]))
        placed = [json.loads(line) for line in (destination/"pages.jsonl").read_bytes().splitlines()]
        self.assertEqual(Counter(Counter(line["id"] for page in placed for line in page["lines"]).values()),
                         {4:40,16:2})
        refs = [json.loads(line) for line in (destination/"manifest.jsonl").read_bytes().splitlines()]
        self.assertTrue(all({k:r[k] for k in panel.ink.KEYS} == i for r,i in zip(refs,items,strict=True)))
        path = destination/"inputs"/items[0]["img"]
        path.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            panel.ink.load_image(destination/"inputs",items[0])


if __name__ == "__main__":
    unittest.main()
