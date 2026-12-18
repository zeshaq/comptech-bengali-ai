"""CPU checks for the receipt panel. No model, decoding or semantic comparator calls."""
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import date
from itertools import product
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import line_guard_set as guard


class GuardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = guard.build()

    def test_replay_without_selector(self):
        with patch.object(guard.syntax, "_current", side_effect=AssertionError), \
             patch.object(guard.syntax, "select", side_effect=AssertionError), \
             patch.object(guard.syntax, "explain", side_effect=AssertionError):
            self.assertEqual(guard.build(), self.rows)
            summary = guard.audit(self.rows)
        self.assertEqual(summary["candidate_scripts"], dict(bengali=480,ascii=480,mixed=480))
        self.assertEqual(summary["supported_fields"], {0:26,1:100,2:82,3:32})
        self.assertEqual((summary["misleading_notes"],summary["labels"]), (120,72))
        self.assertEqual(len({p["id"] for p,r in self.rows}), 240)
        for f in guard.FIELDS:
            self.assertEqual(summary["positions"][f], {i:15 for i in range(1,9)})
            self.assertEqual(summary["reasons"][f], dict(unique=120,absent=56,duplicate=32,conflict=32))

    def test_group_edits_and_distances(self):
        groups = defaultdict(dict)
        counts, near = Counter(), Counter()
        for page,ref in self.rows:
            self.assertEqual(page.keys(), {"id","text"})
            groups[ref["group"]][ref["state"],ref["order"]] = page["text"].splitlines(),ref
        self.assertEqual(len(groups), 60)
        for rows in groups.values():
            lines, ref = rows[0,0]
            target, edit = ref["target"],ref["change"]
            after, revised = rows[1,0]
            counts[target,edit] += 1
            for i in (0,1):
                self.assertEqual(rows[i,0][0][::-1], rows[i,1][0])
                for field, n in rows[i,0][1]["answers"].items():
                    self.assertEqual(rows[i,1][1]["answers"][field], 9-n if n else None)
            for f, spans in ref["candidates"].items():
                distance = abs(spans[0]["line"] - spans[1]["line"])
                self.assertNotIn(distance, (0,2))
                near[target,edit,f] += int(distance == 1)
                if f != target:
                    self.assertEqual(revised["candidates"][f], spans)
                    continue
                changed = {i for i in range(8) if lines[i] != after[i]}
                self.assertLessEqual(changed, {p["line"]-1 for p in spans})
                self.assertEqual(len(changed), 2 if edit.startswith("swap") else 1)
                self.assertEqual(revised["reasons"][f], {"duplicate":"duplicate", "conflict":"conflict",
                                 "withdraw":"absent"}.get(edit, "unique"))
        self.assertEqual(counts, {k:4 for k in product(guard.FIELDS,guard.CHANGES)})
        self.assertEqual(near, {k:2 for k in product(guard.FIELDS,guard.CHANGES,guard.FIELDS)})

    def test_independent_calendar(self):
        dates, groups = Counter(), defaultdict(set)
        field = guard.FIELDS[2]
        for page, ref in self.rows:
            if not ref["answers"][field]:
                continue
            pair = sorted(ref["candidates"][field],key=lambda p:p["line"] != ref["answers"][field])
            calendar = []
            for p in pair:
                line = page["text"].splitlines()[p["line"]-1]
                fields = re.findall(r"\d+",line)
                if len(fields[2]) == 4:
                    fields.reverse()
                calendar.append(date(*map(int,fields)))
            a,b = calendar
            rel = "earlier" if a < b else "later" if a > b else "equal"
            dates[rel] += 1
            groups[ref["group"]].add(rel)
            if any(w in line for w in ("আবার ছাপার", "পুনর্মুদ্রণ", "আবেদন", "ওয়ারেন্টি", "নথিভুক্ত")):
                self.assertLess(a,b)
            if "আগের রসিদ" in line or "ক্রয়াদেশ" in line:
                self.assertGreater(a,b)
            if a == b or ref["target"] == field and ref["change"].startswith("swap"):
                self.assertTrue(any(w in line for w in ("অন্য ক্রেতা","অন্য দোকান","আলাদা বিল")))
        self.assertEqual(dates, dict(earlier=50,later=50,equal=20))
        self.assertEqual(Counter(tuple(sorted(x)) for x in groups.values()),
                         {("earlier",):11, ("later",):10, ("earlier","later"):8, ("equal",):7})

    def test_refuse_reprints_and_components_in_swaps(self):
        for f, pair in [(1, ("৳12000.00","৳2000.00")), (2, ("01/01/2020","03/01/2020"))]:
            key = guard.FIELDS[f]
            ref = dict(answers={key:1},reasons={key:"unique"},target=key,change="swap_values")
            facts = [(1,guard.CURRENT[f][1],pair[0]),(2,guard.OTHER[f][0],pair[1])]
            with self.assertRaisesRegex(ValueError,"Dependent"):
                guard._relation(f,ref,facts)
            ref["change"] = "withdraw"
            self.assertIn(guard._relation(f,ref,facts), ("lower","higher"))
            bad = [(1,facts[0][1],pair[1]),(2,facts[1][1],pair[0])]
            with self.assertRaises(ValueError):
                guard._relation(f,ref,bad)

    def test_digit_and_label_guards(self):
        a,b = (guard._keys(2,s) for s in ("০৪/01/2019","2019.01.04"))
        self.assertEqual(a[-1],b[-1])
        a,b = (guard._keys(0,s) for s in ("CM/২১০০৪৩","PX-00210043"))
        self.assertEqual(a[2:],b[2:])
        with self.assertRaises(ValueError):
            guard._keys(2,"31/02/২০১৯")
        with patch.object(guard,"PINS",{"line_roles_control.py":"0"*64}):
            with self.assertRaisesRegex(ValueError,"Changed source"):
                guard.build()
        with patch.object(guard,"OTHER",(guard.base.OTHER[0], *guard.OTHER[1:])):
            with self.assertRaisesRegex(ValueError,"Overlapping label"):
                guard.build()

    def test_fail_closed_on_corruption(self):
        page, ref = self.rows[0]
        f = guard.FIELDS[0]
        for attr, bad in (("line",0), ("start",1), ("current",0)):
            candidate = deepcopy(ref)
            candidate["candidates"][f][0][attr] = bad
            with self.assertRaises(ValueError):
                guard._verify_page(page,candidate)
        with self.assertRaises(ValueError):
            guard.audit(self.rows[:-1])
        with self.assertRaises(ValueError):
            guard.audit(self.rows[::-1])
        with self.assertRaises(ValueError):
            guard._verify_page(dict(page,role=True),ref)
        with self.assertRaises(ValueError):
            guard.audit([(page,dict(ref,group="0"*64)), *self.rows[1:]])

    def test_one_time_blind_stage(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)/"stage"
            pin = guard.prepare(root)
            self.assertEqual(pin,guard.prepare(root,verify=True))
            self.assertEqual(pin,guard.digest((root/"summary.json").read_bytes()))
            path = root/"inputs/pages.jsonl"
            self.assertEqual(list(path.parent.iterdir()),[path])
            raw = path.read_bytes()
            self.assertEqual(len(guard.prompt.build(raw)),480)
            summary = json.loads((root/"summary.json").read_bytes())
            self.assertEqual(summary["inputs_sha256"],guard.digest(raw))
            self.assertEqual(summary["prompts_sha256"],guard.digest(guard.pack(guard.prompt.build(raw))))
            with self.assertRaises(FileExistsError):
                guard.prepare(root)
            path.chmod(0o644)
            with self.assertRaises(ValueError):
                guard.prepare(root,verify=True)
            path.chmod(0o600)
            path.write_bytes(raw+b" ")
            with self.assertRaises(ValueError):
                guard.prepare(root,verify=True)
            path.write_bytes(raw)
            (path.parent/"role").symlink_to(root/"references.jsonl")
            with self.assertRaises(ValueError):
                guard.prepare(root,verify=True)


if __name__ == "__main__":
    unittest.main()
