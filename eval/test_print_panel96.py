"""Study 96 checks. Invented inputs only, no previous data or model."""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

if __package__:
    from . import print_panel96 as m
else:
    import print_panel96 as m


def sample(row, split):
    rng = Random(row["group"]+"/toy")
    for attempt in range(1, 1001):
        words = m.propose(row, split, rng)
        if words is not None:
            return dict(row, texts=words, attempts=attempt)
    raise AssertionError("Synthetic pair exhausted")


def blind(refs):
    return [{k: r[k] for k in m.ink.KEYS} for r in refs]


class Assignments(unittest.TestCase):
    def test_training_cells_and_controls(self):
        rows = m.design("train")
        self.assertEqual(len({r["group"] for r in rows}), 18432)
        self.assertEqual(Counter(r["kind"] for r in rows), m.COUNTS["train"])
        cells = defaultdict(list)
        negatives = defaultdict(list)
        for r in rows:
            if r["kind"] == "single":
                cells[tuple(r[k] for k in m.FACTORS[:5])].append(r)
            elif r["kind"] != "blank":
                negatives[r["face"], r["size"], r["contrast"], r["kind"], r["script"]].append(r)
        self.assertEqual(len(cells), 512)
        for cell, group in cells.items():
            self.assertEqual(Counter((r["length"], r["leading"]) for r in group),
                             {k: 3 for k in product(range(7, 11), (False, True))})
            self.assertEqual(Counter(r["quality"] for r in group), {None: 12, 52: 6, 82: 6})
            for q, n in ((None, 6), (52, 3), (82, 3)):
                subset = [r for r in group if r["quality"] == q]
                self.assertEqual(Counter(r["leading"] for r in subset), {False: n, True: n})
                if cell[3] in ("alternating", "block"):
                    self.assertEqual(Counter(r["first"] for r in subset), {"ascii": n, "bengali": n})
        self.assertEqual(len(negatives), 64*10)
        for (*_, kind, script), group in negatives.items():
            size = 12 if kind in ("bn", "en") else 8
            self.assertEqual(Counter(r["quality"] for r in group), {None: size//2, 52: size//4, 82: size//4})
            if kind in ("pair", "code"):
                lengths = (8, 10) if kind == "pair" else (10, 12)
                self.assertEqual(Counter((r["length"], r["leading"]) for r in group),
                                 {k: 2 for k in product(lengths, (False, True))})
                if script in m.SCRIPTS[2:]:
                    for q, n in ((None, 2), (52, 1), (82, 1)):
                        self.assertEqual(Counter(r["first"] for r in group if r["quality"] == q),
                                         {"ascii": n, "bengali": n})

    def test_development_factors_without_identity_reuse(self):
        current, previous = m.design("dev"), m.old.design()
        def factors(rows):
            return Counter(tuple(r[k] for k in ("kind", *m.FACTORS)) for r in rows)
        self.assertEqual(factors(current), factors(previous))
        self.assertEqual(len(current), 2496)
        self.assertEqual(len({r["group"] for r in current+previous}), 4992)
        self.assertFalse(any("quality" in r for r in current))

    def test_odd_length_grouping_and_twin(self):
        row = dict(kind="single", format="grouped")
        for digits, marks in (("০১২34৫৬", "৳০১,২34.৫৬"), ("0123৪৫৬৭৮", "৳01,23,৪৫৬.৭৮")):
            self.assertEqual(m.token(row, digits), marks)
            self.assertEqual(dict(m.old.views(dict(row, texts=[marks]))), {"amount": [marks], "digits": [digits]})
            self.assertEqual(m.token(dict(row, format="bare"), digits), digits[:-2]+"."+digits[-2:])


class Guard(unittest.TestCase):
    def test_history_and_detector_omission(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pins = {str(i): m.key(str(i)) for i in range(148)}
            earlier = {k: ("images", {v}) for k, v in pins.items()}
            expected = dict(pins)
            for stage in m.history91.BANDS:
                base = root/"panel91"/stage
                base.mkdir(mode=0o700, parents=True)
                base.parent.chmod(0o700)
                for name in (*m.history91.INVENTORY, "rule_only"):
                    path = base/(name+".sha256")
                    path.write_text(m.key(stage+name)+"\n")
                    path.chmod(0o600)
                    expected[str(path.relative_to(root))] = m.ink.digest(path)
            with patch.object(m.history91, "history", side_effect=lambda r: (defaultdict(set), dict(earlier),
                                                                              dict(pins))), \
                    patch.object(m, "GUARD", m.key(m.t.render.encode(expected))):
                pool, lists, actual = m.history(root)
                self.assertEqual(actual, expected)
                self.assertEqual(len(pool["crops"]), 6)
                self.assertEqual(Counter(m.exposure(defaultdict(set), lists).values()), {None: 6, 0: 178})
                path.write_text(m.key("different")+"\n")
                self.assertRaisesRegex(ValueError, "Historical drift", m.history, root)

    def test_atomic_numeric_reservations_and_bands(self):
        for split in m.PLANS:
            rows = m.design(split)
            for kind in ("single", "pair", "code"):
                row = sample(next(r for r in rows if r["kind"] == kind and r["leading"]
                                  and r["script"] == "block"), split)
                used = defaultdict(set)
                self.assertTrue(m.reserve(row, split, defaultdict(set), used))
                self.assertFalse(m.reserve(row, split, defaultdict(set), used))
                raw = [m.panel.k.digits(w) for w in row["texts"]]
                if kind == "pair":
                    raw.append("".join(raw))
                    self.assertIn(m.key("".join(row["texts"])), used["words"])
                if kind == "code":
                    code, = row["texts"]
                    for i in row["slots"]:
                        changed = code[:i]+code[i].swapcase()+code[i+1:]
                        self.assertIn(m.key(changed.translate(m.t.cw.TO_BN)), used["words"])
                self.assertEqual(used["values"], {m.key(v) for r in raw for v in (r, r.lstrip("0"))})
                self.assertTrue(all(int(h[:2], 16) in m.BANDS[split] for h in used["values"]))
                self.assertEqual(used["aliases"], {m.key(r.lstrip("0").zfill(n)) for r in raw
                                                   for n in range(len(r.lstrip("0")), 25)})
                other = "train" if split == "dev" else "dev"
                self.assertFalse(m.reserve(row, other, defaultdict(set), defaultdict(set)))
                for name, values in used.items():
                    for value in values:
                        pool, fresh = defaultdict(set), defaultdict(set)
                        pool[name].add(value)
                        self.assertFalse(m.reserve(row, split, pool, fresh))
                        self.assertFalse(any(fresh.values()))

    def test_compound_case_and_family(self):
        for split in m.PLANS:
            for lang in ("bn", "en"):
                word = m.compounds(split, defaultdict(set), lang)[0]
                row = dict(kind=lang, texts=[word])
                used = defaultdict(set)
                self.assertTrue(m.reserve(row, split, defaultdict(set), used))
                self.assertIn(m.t.spacing.family(word), used["families"])
                pool = defaultdict(set)
                pool["labels"].add(m.key(word.upper()))
                self.assertFalse(m.reserve(row, split, pool, defaultdict(set)))


class Captures(unittest.TestCase):
    def test_render_and_verify_against_independent_encoding(self):
        for split in m.PLANS:
            design = m.design(split)
            rows = [sample(next(r for r in design if r["kind"] == "single" and r.get("quality") == q),
                           split) for q in (m.QUALITY if split == "train" else (None,))]
            rows += [sample(next(r for r in design if r["kind"] == kind), split)
                     for kind in ("code", "pair", "blank")]
            with TemporaryDirectory() as tmp:
                root = Path(tmp)/split
                store = m.panel.old.Storage(root, "inputs", False)
                with patch.object(m.ink.Line, "observe", side_effect=AssertionError("Unexpected detection")):
                    refs, ledger = m.draw(store, rows, defaultdict(set), defaultdict(set), map)
                store.finish()
                ledger = json.loads(json.dumps(ledger))
                inputs = blind(refs)
                self.assertEqual(len(refs), 9 if split == "train" else 10)
                m.align(root, rows, ledger, refs, inputs)
                for source in rows:
                    for view, texts in m.old.views(source):
                        _, original, boxes = m.prior.render(dict(source, texts=texts))
                        group = [r for r in refs if r["group"] == source["group"] and r["view"] == view]
                        self.assertEqual(len(group), 1 if split == "train" else 2)
                        for r in group:
                            self.assertEqual(r["words"], boxes)
                            capture = r["capture"]
                            image = original
                            if capture != "original":
                                q = source.get("quality", 65)
                                self.assertEqual(capture, f"jpeg{q}")
                                with BytesIO() as buf:
                                    original.save(buf, format="JPEG", quality=q)
                                    raw = buf.getvalue()
                                evidence = next(e for e in ledger if e["group"] == source["group"]
                                                and e["view"] == view)
                                self.assertEqual(evidence["captures"][capture]["jpeg"], sha256(raw).hexdigest())
                                with Image.open(BytesIO(raw)) as decoded:
                                    image = decoded.copy()
                            with Image.open(root/"inputs"/r["img"]) as actual:
                                self.assertEqual(actual.tobytes(), image.tobytes())
                swapped = deepcopy(refs)
                swapped[0]["capture"] = "invalid"
                self.assertRaisesRegex(ValueError, "reference", m.align, root, rows, ledger, swapped, inputs)
                self.assertRaisesRegex(ValueError, "ledger", m.align, root, rows, ledger[:-1], refs, inputs)
                self.assertRaisesRegex(ValueError, "Unordered", m.align, root, rows, ledger, refs, inputs[::-1])
                with (root/"inputs"/inputs[0]["img"]).open("ab") as stream:
                    stream.write(b"x")
                self.assertRaises(ValueError, m.align, root, rows, ledger, refs, inputs)


if __name__ == "__main__":
    unittest.main()
