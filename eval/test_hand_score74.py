"""Check the bridge to 67 with invented page slots and deliberately divergent controls."""
from copy import deepcopy
from importlib.util import find_spec
import unittest

READY = all(find_spec(k) for k in ("cv2","PIL","numpy"))
if READY:
    from eval import hand_score74 as scoring
    from eval.test_hand_metrics67 import box, records, reference


@unittest.skipUnless(READY,"Use benchmark image runtime")
class Bridge(unittest.TestCase):
    def make(self):
        q,r = box(),box(y=20)
        old = [(q,0,0,True),(r,1,1,True)]
        page,ctrl = records(0,old,[(q,0)],[(q,2),(r,3)])
        _,added = records(0,old,[(q,0),(r,1),(box(y=60),1)])
        new = dict(id=page["id"],routes=dict(learnt=added["routes"]["v3"]))
        return [page],[ctrl],[new],{512:2}

    def test_joined_evidence(self):
        pages,old,new,sizes = self.make()
        old_copy,new_copy = deepcopy(old),deepcopy(new)
        plans = scoring.plans(pages,old,new,sizes)
        self.assertEqual((old,new),(old_copy,new_copy))
        self.assertEqual(plans["v5"].geometry["v3"]["matched"],2)
        self.assertEqual(plans["v3"].geometry["v3"]["matched"],1)
        self.assertEqual(plans["v5"].geometry["v5"]["extra"],1)
        offset = scoring.obs.old.COUNTS[512]
        txt = {(512,i):t for i,t in [(0,"ক"),(1,"খ"),(2,"০"),(3,"১"),(offset,"ক"),(offset+1,"খ")]}
        refs = reference((0,True,"ক"),(0,True,"খ"))
        archive = ["ক","খ"]
        baseline = scoring.metrics.prepare(pages,old)
        def get(plan):
            return scoring.metrics.score(plan,refs,{k:txt[k] for k in plan.slots},archive)
        reports = {k:get(p) for k,p in plans.items()}
        result = scoring.reduce_reports(reports,get(baseline))
        self.assertEqual(set(result["paired"]),{"learnt_minus_"+k for k in scoring.metrics.ROUTES})
        x = result["routes"]["learnt"]
        self.assertEqual(x["pages"]["total"]["extra_nonempty"],1)
        self.assertEqual(x["all"]["total"]["exact"],2)
        self.assertEqual(x["pages"]["total"]["exact"],0)
        self.assertEqual(scoring.layout_effect(plans["v5"],refs,txt,"v5")["extra"]["g_err"],
                         x["pages"]["total"]["g_err"])
        changed = get(baseline)
        changed["routes"]["v5"]["pages"]["total"]["g_err"] += 1
        with self.assertRaises(ValueError):
            scoring.reduce_reports(reports,changed)

    def test_missing_input(self):
        pages,old,new,sizes = self.make()
        for n in (1,3):
            with self.assertRaises(ValueError):
                scoring.plans(pages,old,new,{512:n})
        new[0]["id"] = "other"
        with self.assertRaises(ValueError):
            scoring.plans(pages,old,new,sizes)
