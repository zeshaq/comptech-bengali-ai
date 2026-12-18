"""Study 71 design and custody tests. No model, selector or historical inputs."""
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import date
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import role71_eval as panel


class PanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Keep the actual generated roster in memory throughout these tests.
        cls.files, cls.records = panel.artifacts()
        cls.groups = defaultdict(dict)
        for page, ref in cls.records:
            cls.groups[ref["group"]][ref["state"], ref["order"]] = page, ref

    def test_blind_contract_and_initial_digests(self):
        keys = []
        summary = json.loads(self.files["summary.json"])
        blind = self.files["inputs/pages.jsonl"]
        refs = self.files["references.jsonl"]
        self.assertEqual(sha256(blind).hexdigest(), summary["inputs_sha256"])
        self.assertEqual(sha256(refs).hexdigest(), summary["references_sha256"])
        self.assertEqual(summary["inputs_sha256"], "2cbac8b5ca639375d0b6eb024a495a5a97aedf945edc6c4446118972e009f11f")
        self.assertEqual(summary["references_sha256"], "a312e4a09f4a0c7de576a48a7188d5e3563033c64b400327e82586effbadd734")
        self.assertEqual(len(self.records), 384)
        for row, ref in zip(map(json.loads, blind.splitlines()), map(json.loads, refs.splitlines()), strict=True):
            self.assertEqual(set(row), {"id", "lines"})
            self.assertEqual(len(row["lines"]), 8)
            self.assertTrue(all(panel.clean_line(s) for s in row["lines"]))
            key = sha256("\n".join(row["lines"]).encode()).hexdigest()
            self.assertTrue(key == row["id"] == ref["id"])
            keys.append(key)
        self.assertEqual(keys, sorted(set(keys)))

    def test_independently_reviewed_claims(self):
        # Before and after rotating complete note/heading pairs, all 2,304
        # typed lines, positions, reference decisions and spans must match.
        typed = []
        for page, ref in self.records:
            item = {k: v for k, v in ref.items() if k not in ("id", "group")}
            item["strings"] = [page["lines"][c["line"]-1]
                               for f in panel.FIELDS for c in ref["candidates"][f]]
            typed.append(panel.pack(item))
        self.assertEqual(sha256(b"".join(sorted(typed))).hexdigest(),
                         "531232975199763a7908046413f8b3a4673ac005c5db9aeb11c69f4c8cc45ff6")

    def test_positions_and_cue_balance_without_reversal(self):
        for f in panel.FIELDS:
            directed, counts, cues = Counter(), Counter(), Counter()
            for page, ref in self.records:
                if ref["order"]:
                    continue
                pair = ref["candidates"][f]
                i, j = [c["line"] for c in pair]
                if not ref["state"]:
                    counts.update((i, j))
                answer = ref["answers"][f]
                if answer is not None:
                    other = i+j-answer
                    directed[answer, other] += 1
                    a, b = page["lines"][answer-1], page["lines"][other-1]
                    cues["short"] += len(a) < len(b)
                    cues["long"] += len(a) > len(b)
                    cues["fewer"] += len(a.split()) < len(b.split())
                    cues["more"] += len(a.split()) > len(b.split())
            self.assertEqual(counts, dict.fromkeys(range(1,9), 24))
            self.assertEqual(directed, dict.fromkeys(permutations(range(1,9), 2), 2))
            self.assertEqual(cues, dict(short=56, long=56, fewer=56, more=56))

    def test_bindings_and_claim_multiplicity(self):
        support = Counter()
        roles = {f: Counter() for f in panel.FIELDS}
        tied = {f: Counter() for f in panel.FIELDS}
        for page, ref in self.records:
            lines = page["lines"]
            selected = panel.binder.bind("\n".join(lines), ref["answers"])
            support[sum(bool(x) for x in selected.values())] += 1
            for f, pair in ref["candidates"].items():
                live = [c for c in pair if c["current"]]
                self.assertEqual(ref["answers"][f], live[0]["line"] if len(live) == 1 else None)
                self.assertEqual(ref["reasons"][f] == "unique", len(live) == 1)
                if len(live) == 1:
                    self.assertTrue(all(live[0][k] == v for k, v in selected[f].items()))
                values = {lines[c["line"]-1][c["start"]:c["end"]] for c in pair}
                self.assertEqual(ref["reasons"][f] == "duplicate", len(live) == 2 and len(values) == 1)
                self.assertEqual(ref["reasons"][f] == "conflict", len(live) == 2 and len(values) == 2)
                if len(live) == len(values) == 1:
                    tied[f].update(c["role"] for c in pair if not c["current"])
                roles[f][ref["reasons"][f]] += 1
        self.assertEqual(support, {0:36, 1:108, 2:156, 3:84})
        for f in panel.FIELDS:
            self.assertEqual(roles[f], dict(unique=224, absent=64, duplicate=48, conflict=48))
            self.assertEqual(tied[f], dict(revoked=40, unrelated=24))

    def test_edits_and_permutations(self):
        self.assertEqual(len(self.groups), 96)
        counts = Counter()
        for slots in self.groups.values():
            self.assertEqual(len(slots), 4)
            target, change = (slots[0,0][1][k] for k in ("target","change"))
            counts[target, change] += 1
            self.assertTrue(any(any(r["answers"].values()) for _,r in slots.values()))
            for s in (0,1):
                (p, a), (q, b) = slots[s,0], slots[s,1]
                self.assertTrue(p["lines"] == q["lines"][::-1])
                for f in panel.FIELDS:
                    answer = a["answers"][f]
                    self.assertEqual(b["answers"][f], None if answer is None else 9-answer)
            for order in (0,1):
                (p, a), (q, b) = slots[0,order], slots[1,order]
                edits = {i for i, (x,y) in enumerate(zip(p["lines"], q["lines"], strict=True), 1) if x != y}
                self.assertEqual(len(edits), 2 if change.startswith("swap") else 1)
                self.assertLessEqual(edits, {x["line"] for x in a["candidates"][target]})
                before, after = a["answers"][target], b["answers"][target]
                if change.startswith("swap"):
                    self.assertTrue(before and after)
                    self.assertEqual(before == after, change == "swap_values")
                else:
                    self.assertNotEqual(before is None, after is None)
                for f in panel.FIELDS:
                    if f != target:
                        self.assertEqual(a["answers"][f], b["answers"][f])
                        self.assertTrue(a["candidates"][f] == b["candidates"][f])
        self.assertEqual(counts, {(f, op): 4 for f in panel.FIELDS for op in panel.CHANGES})

    def test_value_keys_and_invalid_surfaces(self):
        self.assertEqual(panel.value_key(panel.DATE, "২০২০-০২-২৯"), date(2020,2,29).toordinal())
        self.assertEqual(panel.value_key(panel.DATE, "২৯.০২.২০২০"), date(2020,2,29).toordinal())
        self.assertEqual(panel.value_key(panel.TOTAL, "৳ ২,০৬৭.৫০"), 206750)
        self.assertEqual(panel.value_key(panel.TOTAL, "২০৬৭ টাকা"), 206700)
        self.assertEqual(panel.value_key(panel.NUMBER, "ক/০০০৯৯"), 99)
        with self.assertRaises(ValueError):
            panel.value_key(panel.DATE, "২৯/০২/২০২১")
        self.assertTrue(panel.clean_line("ক"*128))
        for line in ("", "ক"*129, " ক", "ক ", "ক\nখ", "ক\rখ", "A", "১2", "ক\u200bখ", "গো"):
            self.assertFalse(panel.clean_line(line))

    def test_global_extremes_and_numeric_polarity(self):
        summary = json.loads(self.files["summary.json"])["counts"]["by_field"]
        for f in panel.FIELDS:
            stats = summary[f]
            self.assertEqual(len(stats["unique_extremes"]), 8)
            self.assertGreater(min(stats["unique_extremes"].values()), 0)
            self.assertEqual(stats["numeric_relation"], dict(lower=80, higher=80, equal=64))
            self.assertEqual(stats["distinct_literals"], 164)
            self.assertEqual(stats["value_side"], dict(left=112, right=112))
            self.assertTrue(all(55 <= x <= 57 for x in stats["canonical_earlier_merged_distinct"]))

    def test_group_tampering(self):
        changes = {f: panel.allowed_forms(f)[1] for f in panel.FIELDS}
        group = deepcopy(next(iter(self.groups.values())))
        group[0,1][1]["target"] = "other"
        with self.assertRaises(ValueError):
            panel.check_group(group, changes)
        group = deepcopy(next(iter(self.groups.values())))
        group[0,1][0]["lines"].reverse()
        with self.assertRaises(ValueError):
            panel.check_group(group, changes)
        del group[0,1]
        with self.assertRaises(ValueError):
            panel.check_group(group, changes)

    def test_reference_corruption(self):
        forms = {f: panel.allowed_forms(f)[0] for f in panel.FIELDS}
        for defect in ("boolean", "offset", "current", "role", "abstain", "reason", "order"):
            page, ref = deepcopy(next(x for x in self.records if x[1]["answers"][panel.NUMBER]))
            f = panel.NUMBER
            c = ref["candidates"][f][0]
            if defect == "boolean":
                ref["answers"][f] = True
            elif defect == "offset":
                c["start"] += 1
            elif defect == "current":
                c["current"] = not c["current"]
            elif defect == "role":
                c["role"] = "unknown"
            elif defect == "abstain":
                ref["answers"][f] = None
            elif defect == "order":
                ref["candidates"][f].reverse()
            else:
                ref["reasons"][f] = "absent"
            with self.assertRaises(ValueError):
                panel.check_page(page, ref, forms)
        for bad in (self.records[::-1], self.records[:-1], self.records[:-1]+self.records[:1]):
            with self.assertRaises(ValueError):
                panel.audit(bad)


class CustodyTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name) / "toy"
        # Test file handling with toy bytes only. Keep the actual panel off disk.
        files = {"inputs/pages.jsonl": b"toy\n", "references.jsonl": b"side\n", "summary.json": b"receipt\n"}
        mock = patch.object(panel, "artifacts", return_value=(files, ["ok"]))
        mock.start()
        self.addCleanup(mock.stop)
        self.pin = panel.stage(self.root)

    def test_exclusive_owner_and_exact_replay(self):
        self.assertEqual(panel.verify(self.root, self.pin), ["ok"])
        for path in (self.root, *self.root.rglob("*")):
            self.assertEqual(os.stat(path).st_mode & 0o077, 0)
        with self.assertRaises(ValueError):
            panel.stage(self.root)
        with self.assertRaises(ValueError):
            panel.verify(self.root, "0"*64)
        for name in ("inputs/pages.jsonl", "references.jsonl", "summary.json"):
            path = self.root/name
            raw = path.read_bytes()
            path.write_bytes(raw+b" ")
            with self.assertRaises(ValueError):
                panel.verify(self.root, self.pin)
            path.write_bytes(raw)
        self.assertEqual(panel.verify(self.root, self.pin), ["ok"])

    def test_reject_extra_label_and_insecure_or_redirected_artifacts(self):
        label = self.root/"inputs/extra.json"
        label.touch(mode=0o600)
        with self.assertRaises(ValueError):
            panel.verify(self.root, self.pin)
        label.unlink()
        path = self.root/"references.jsonl"
        path.chmod(0o640)
        with self.assertRaises(ValueError):
            panel.verify(self.root, self.pin)
        path.chmod(0o600)
        outside = self.root.parent/"external"
        os.link(path, outside)
        with self.assertRaises(ValueError):
            panel.verify(self.root, self.pin)
        path.unlink()
        path.symlink_to(outside)
        with self.assertRaises(ValueError):
            panel.verify(self.root, self.pin)


if __name__ == "__main__":
    unittest.main()
