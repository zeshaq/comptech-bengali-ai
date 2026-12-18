"""Invented position, identity, and decision tests with no private inputs."""
from copy import deepcopy
import unittest

from . import hand_guard98_score as study
from .test_hand_metrics67 import box, records, reference


class Assignment(unittest.TestCase):
    def make(self):
        a,b,c = box(), box(y=25), box(y=60)
        targets = [(a,0,0,True), (b,1,1,False)]
        page, direct = records(0, targets, [(a,0),(c,1)], [(b,2),(a,3)])
        _, case = records(0, targets, [(a,0),(b,2)])
        sample = dict(id=page["id"], routes=dict(base=direct["routes"]["v3"],
                      learned=direct["routes"]["v5"], guard=case["routes"]["v3"]))
        gpu = dict(id=page["id"], routes=dict(learnt=deepcopy(direct["routes"]["v3"])))
        return [page], [direct], [sample], [gpu], {512:1000}

    def test_shared_slots_and_distinct_hardware(self):
        args = self.make()
        snapshot = deepcopy(args)
        plans = study.plans(*args)
        self.assertEqual(args, snapshot)
        self.assertEqual(len(plans), 4)
        shift = study.obs.old.COUNTS[512]
        self.assertEqual(plans["base_minus_gpu"].slots, {(512,i) for i in (0,1,1000,1001,shift,shift+1)})
        self.assertEqual(plans["guard_minus_base"].slots, {(512,i) for i in (0,1,shift,shift+1,shift+2)})
        self.assertEqual(study.assignments(plans["guard_minus_base"])["gained"], 1)
        self.assertEqual(study.assignments(plans["guard_minus_learned"])["reassigned"], 2)
        texts = {(512,i):t for i,t in ((0,"ক"),(1,"খ"),(shift,"ক"),(shift+1,"১"),(shift+2,"খ"))}
        refs = reference((0, True, "ক"), (0, False, "খ"))
        r = study.metrics.score(plans["guard_minus_base"], refs, texts, ["ক", "খ"])
        self.assertEqual(r["routes"]["v3"]["pages"]["total"]["extra_nonempty"], 1)
        self.assertEqual(r["routes"]["v5"]["pages"]["total"]["exact"], 1)
        self.assertEqual(r["paired"]["v5_minus_v3"]["all"]["total"]["exact_gained"], 1)

    def test_invalid_controls(self):
        args = self.make()
        args[3][0]["routes"]["learnt"]["crops"][1]["quad"] = box(y=25)
        with self.assertRaises(ValueError):
            study.plans(*args)
        args = self.make()
        args[2][0]["id"] = "other"
        with self.assertRaises(ValueError):
            study.plans(*args)

    def test_hardware_mapping_is_by_verified_slot(self):
        def row(i, text):
            return dict(bucket=512, slot=i, raw={k:text for k in study.obs.replay.KEYS})
        mapping = {(512,0):(512,2), (512,1):(512,1)}
        gpu = [row(0,[1]), row(1,[2])]
        cpu = [row(0,[2]), row(1,[2]), row(2,[1])]
        self.assertEqual(study.drift(gpu, cpu, mapping)["beam_lm"], dict(n=2, raw=0, logical=0))
        cpu[2]["raw"]["beam_lm"] = [2]
        self.assertEqual(study.drift(gpu, cpu, mapping)["beam_lm"], dict(n=2, raw=1, logical=1))
        with self.assertRaises(ValueError):
            study.transport(cpu[::-1], {512:3}, {512:10}, "beam", "কখ")

    def test_every_primary_check_is_required(self):
        totals = dict(exact=20, digits_ok=3, value_ok=4, conj_ok=18, invented_digits=2)
        control = dict(pages=dict(total=dict(exact=2)), all=dict(total=totals))
        routes = dict(base=control, guard=deepcopy(control))
        effect = dict(paired_95_pp=[-3., -.1], undefined_draws=0)
        diff = dict(bootstrap=dict(metrics=dict(ger=effect)), delta_pp=dict(ger=-1.))
        report = dict(routes=routes, paired=dict(guard_minus_base=dict(pages=diff)))
        geometry = {m:dict(matched=45, ordered_pages=4) for m in routes}
        width = {str(w):dict(lost=0) for w in study.obs.WIDTHS}
        costs = dict(compared_to_base=dict(guard=width))
        gate = lambda: study.decision(report, geometry, costs)
        self.assertTrue(gate()["advance"])
        for data, k, delta in [
            (routes["guard"]["pages"]["total"], "exact", -1), (geometry["guard"], "matched", -1),
            (geometry["guard"], "ordered_pages", -1), (width["512"], "lost", 1),
            (effect, "undefined_draws", 1), (effect["paired_95_pp"], 1, .1),
            *((routes["guard"]["all"]["total"], k, 1 if k == "invented_digits" else -1) for k in totals)
        ]:
            data[k] += delta
            self.assertFalse(gate()["advance"])
            data[k] -= delta


if __name__ == "__main__":
    unittest.main()
