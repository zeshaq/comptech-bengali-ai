"""Verify the paired construction without printing any example, identifier or answer."""
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import date
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unicodedata import normalize

import role_pairs as rp


def underlying(field, s):
    """Independent check that different competing strings really denote different values."""
    text = s.translate(str.maketrans(rp.BN, rp.LATIN))
    if field == rp.NUMBER:
        return "".join(c for c in text if c.isdecimal())
    if field == rp.TOTAL:
        return Decimal(re.sub("[^0-9.]", "", text))
    for i, month in enumerate(rp.MONTHS, 1):
        text = text.replace(normalize("NFC", month), str(i))
    d, m, y = map(int, re.findall("[0-9]+", text))
    return date(y, m, d)


class RolePairsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = rp.build()
        cls.pairs = defaultdict(dict)
        for item, ref in cls.rows:
            cls.pairs[ref["pair"]][ref["member"]] = item, ref

    def test_blind_and_coverage(self):
        ids = [m["id"] for m, _ in self.rows]
        self.assertTrue(ids == sorted(set(ids)) and len(ids) == 256 and len(self.pairs) == 128)
        self.assertEqual(len({m["text"].splitlines()[0] for m, _ in self.rows}), 128)
        present = Counter()
        positions = Counter()
        for m, r in self.rows:
            self.assertTrue(set(m) == {"id", "text"} and m["id"] == sha256(m["text"].encode()).hexdigest())
            self.assertTrue(3 <= len(m["text"].splitlines()) <= 9)
            present[r["slice"]] += sum(s is not None for s in r["answers"].values())
            if r["member"] == "a" and r["slice"] == "core":
                f = r["target"]
                positions[r["kind"], f, r["evidence"][f][0] == r["candidates"][f][0]] += 1
        self.assertEqual(present, {"core": 426, "repeat": 72, "conflict": 56})
        self.assertEqual(positions, {(k, f, pos): n // 2 for k, n in rp.CORE.items()
                                     for f in rp.FIELDS for pos in (False, True)})

    def test_locations_and_uniqueness(self):
        seen = set()
        for pair in self.pairs.values():
            values = set()
            for item, ref in pair.values():
                text = item["text"]
                lines = text.split("\n")
                for f in rp.FIELDS:
                    answer = ref["answers"][f]
                    repeated = ref["kind"] == "repeat" and ref["member"] == "b" and f == ref["target"]
                    self.assertTrue(len(ref["evidence"][f]) == (2 if repeated else int(answer is not None)))
                    if answer is not None:
                        self.assertTrue(text.count(answer) == (2 if repeated else 1))
                    for span in ref["evidence"][f]:
                        self.assertTrue(lines[span["line"] - 1][span["start"]:span["end"]] == answer)
                    candidates = [rp.value(text, p) for p in ref["candidates"][f]]
                    values.update(candidates)
                    self.assertEqual(len(set(underlying(f, s) for s in candidates)), len(candidates) - repeated)
                    if f == rp.TOTAL:
                        self.assertTrue(all(any(c in s for c in ("৳", "টাকা", "BDT", "Tk")) for s in candidates))
            self.assertTrue(seen.isdisjoint(values))
            seen.update(values)

    def test_interventions(self):
        counts = Counter()
        for pair in self.pairs.values():
            (a, x), (b, y) = pair["a"], pair["b"]
            f, k = x["target"], x["kind"]
            counts[k] += 1
            old, new = x["answers"][f], y["answers"][f]
            self.assertTrue(all(x["answers"][g] == y["answers"][g] for g in rp.FIELDS if g != f))
            if k == "withdraw":
                self.assertTrue(new is None and b["text"].count(old) == 1)
            elif k == "swap":
                self.assertTrue(new != old and a["text"].count(new) == b["text"].count(old) == 1)
            elif k == "script":
                changes = [(u, v) for u, v in zip(a["text"], b["text"], strict=True) if u != v]
                self.assertTrue(len(changes) == 1 and int(changes[0][0]) == int(changes[0][1]))
                self.assertTrue(underlying(f, old) == underlying(f, new))
            elif k == "zero":
                p = a["text"].index(old) + next(i for i, c in enumerate(old) if c.isdecimal())
                self.assertTrue(b["text"][p] in "০0" and b["text"][:p] + b["text"][p + 1:] == a["text"])
            elif k == "conflict":
                self.assertTrue(new is None and len(y["candidates"][f]) == 2 and not y["evidence"][f])
            elif k == "repeat":
                self.assertTrue(old == new and len({p["line"] for p in y["evidence"][f]}) == 2)
        self.assertEqual(counts, dict(withdraw=30, swap=30, script=18, zero=18, conflict=16, repeat=16))

    def test_corruption(self):
        pair = next(iter(self.pairs.values()))
        for error in ("location", "answer", "pair"):
            (a, x), (b, y) = deepcopy((pair["a"], pair["b"]))
            if error == "location":
                x["evidence"][x["target"]][0]["line"] = 0
            elif error == "answer":
                x["answers"][x["target"]] = None
            else:
                y["pair"] = ""
            with self.assertRaises(ValueError):
                rp.validate_pair((a, x), (b, y))

    def test_private_reconstruction(self):
        with TemporaryDirectory() as d:
            root = Path(d) / "receipts"
            pin = rp.prepare(root)
            self.assertEqual(rp.prepare(root, verify=True), pin)
            self.assertEqual((root / "inputs").stat().st_mode & 0o777, 0o700)
            self.assertEqual((root / "manifest.jsonl").stat().st_mode & 0o777, 0o600)
            for path, expected in (("inputs/manifest.jsonl", "a369332458c2a76fa82d93336ba70c2a1ea2b149910dc4836a36cc3b2a8a5470"),
                                   ("manifest.jsonl", "bdbf25076c9c2454032eff3a134133d80a67ba07d13c2ae9229eea12918a0b72")):
                self.assertEqual(sha256((root / path).read_bytes()).hexdigest(), expected)
            with self.assertRaises(FileExistsError):
                rp.prepare(root)
            (root / "inputs" / "extra").touch()
            with self.assertRaises(ValueError):
                rp.prepare(root, verify=True)
            (root / "inputs" / "extra").unlink()
            (root / "manifest.jsonl").write_bytes(b"")
            with self.assertRaises(ValueError):
                rp.prepare(root, verify=True)


if __name__ == "__main__":
    unittest.main()
