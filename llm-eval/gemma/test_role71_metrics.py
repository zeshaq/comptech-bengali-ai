from copy import deepcopy
import json
import unittest

import role71_metrics as m
import role71_study as s
from test_role71_model import receipt
import line_roles_control as binder


def sample(change):
    pages = []
    for state, order in m.SLOTS:
        lines = receipt().splitlines()
        n = 2
        if state:
            if change == "swap_values":
                lines[1],lines[2] = "নম্বর : খ-০০১০০", "অন্য : ক/০০১০০"
            elif change == "swap_roles":
                lines[1],lines[2] = "অন্য : ক/০০১০০", "নম্বর : খ-০০১০০"
                n = 3
            else:
                n = None
        if order:
            lines.reverse()
        truth = dict(zip(m.FIELDS, [9-x if order and x else x for x in (n,4,None)]))
        candidates = binder.scan("\n".join(lines))
        for f, items in candidates.items():
            for entry in items:
                entry["current"] = truth[f] == entry["line"]
        page = dict(id=len(pages), lines=lines)
        reason = {f:"unique" if i else "absent" for f,i in truth.items()}
        ref = dict(id=len(pages), target=m.FIELDS[0], change=change, state=state, order=order, group=2,
                   answers=truth, reasons=reason, candidates=candidates)
        pages.append((page,ref))
    return pages, [ref["answers"].copy() for _,ref in pages]


class Metrics(unittest.TestCase):
    def test_perfect_edit(self):
        for change in ("swap_roles","swap_values","withdraw"):
            pages, answers = sample(change)
            report, core = m.summarize(pages, answers)
            self.assertTrue(core[2]["full"])
            self.assertEqual(report["edits"]["target_exact"],2)
            self.assertEqual(report["edits"]["other_fields"],4)
            self.assertEqual(report["order"]["mapped"],6)
            self.assertEqual(report["status"]["fields"],12)

    def test_wrong_line_type_and_null(self):
        pages, answers = sample("withdraw")
        answers[0] = dict(zip(m.FIELDS,[3,1,6]))
        answers[1] = dict(zip(m.FIELDS,[None,5,2]))
        answers[2] = None
        answers[3][m.FIELDS[0]] = 6
        d, c = m.summarize(pages, answers)
        self.assertFalse(c[2]["full"])
        self.assertEqual(d["status"]["false_assertions"],3)
        self.assertEqual(d["status"]["invalid"],1)
        self.assertEqual(d["by_reason"]["unique"]["wrong_type"],1)
        self.assertEqual(d["by_reason"]["unique"]["wrong_role"],1)
        self.assertEqual(d["order"]["unusable"],3)

    def test_mislabeled_edit(self):
        pages, answers = sample("withdraw")
        for wrong in ("reinstate", "create_conflict", "resolve_duplicate", "other"):
            for _, ref in pages:
                ref["change"] = wrong
            with self.assertRaises(ValueError):
                m.summarize(pages, answers)

    def test_no_credit_for_malformed_or_capped(self):
        obj = json.dumps(dict.fromkeys(m.FIELDS))
        values, bad = m.choices([dict(text=t, stopped=stopped) for t,stopped in
                             [(obj,False), (obj,True), ('{}',True), ('{"n":1,"n":1}',False)]])
        self.assertEqual(bad, dict(invalid=3, capped=2, malformed=2))
        self.assertEqual(values,[None,dict.fromkeys(m.FIELDS),None,None])

    def test_interval_and_risk(self):
        a = {k: dict(full=False, false=[False]*12) for k in range(96)}
        b = deepcopy(a)
        for row in b.values():
            row["full"] = True
        self.assertEqual(m.paired(a,b)["lower_pp"], 100)
        b[0] = dict(full=False, false=[True]*12)
        self.assertFalse(m.paired(a,b)["passes"])
        self.assertEqual(m.paired(a,b)["extra_false"],12)
        del b[0]
        with self.assertRaises(ValueError):
            m.paired(a,b)

    def test_timing_and_order(self):
        rows = [dict(key=i, stopped=True, tokens=1, ids=[1], text="") for i in range(384)]
        stats = s.performance(rows, [1.0]*96, [512]*384)
        self.assertEqual(stats["requests_per_second"],4.)
        for values, times in ((rows[:-1], [1.]*96), (rows, [True]*96), (rows[::-1], [1.]*96)):
            with self.assertRaises(ValueError):
                s.performance(values,times,[512]*384)
