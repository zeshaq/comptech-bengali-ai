"""Invented records only. No scans, recognizer outputs or private split required."""
from collections import Counter
from copy import deepcopy
from itertools import product
import json
import random
import unittest

if __package__:
    from . import hand_metrics67 as m
else:
    import hand_metrics67 as m

pilot = m.pilot


def box(x=0, y=0, w=10):
    return [[x,y], [x+w,y], [x+w,y+10], [x,y+10]]


def records(group, targets, v3=(), v5=()):
    """targets: (quad, input slot, JPEG index or None, strict). Others: (quad, slot)."""
    lines = []
    for ordinal, (q, _, index, strict) in enumerate(targets, 1):
        r = dict(ordinal=ordinal, quad=q)
        if index is not None:
            r.update(index=index, strict=strict)
        lines.append(r)
    page = dict(id=f"invented-{group}", width=200, height=200, group=group, lines=lines,
                complete=all("index" in row for row in lines))

    def crops(items):
        return dict(crops=[dict(ordinal=i, quad=q, slot=s, bucket=None if s is None else 512,
                                unsupported=s is None) for i, (q, s) in enumerate(items, 1)])

    routes = dict(direct=crops((q, slot) for q, slot, _, _ in targets), v3=crops(v3), v5=crops(v5))
    return page, dict(id=page["id"], routes=routes)


def reference(*lines):
    return pilot.References("কখক্ষ ০১", tuple(pilot.Line(512, i, *line) for i, line in enumerate(lines)))


def outputs(*texts):
    return {(512,i): s for i, s in enumerate(texts)}


class EditTests(unittest.TestCase):
    def equal_dp(self, ref, hyp):
        expected = pilot.gcer.levenshtein_ops(ref, hyp)
        self.assertEqual(m.edits(ref, hyp, align=True), expected)
        self.assertEqual(m.edits(ref, hyp), (expected[0], []))

    def test_exhaustive_repeat_ties(self):
        pairs = [s for n in range(6) for s in product("ab", repeat=n)]
        for ref, hyp in product(pairs, repeat=2):
            self.equal_dp(ref, hyp)

    def test_long_cluster_vectors(self):
        rng = random.Random(67)
        for n in (63, 64, 65, 121, 231, 542):
            vocab = ["ক্ত", "শ", " ", "০", "0", "ক্ষ্ম", "জ্ঞ"]
            self.equal_dp(rng.choices(vocab, k=n), rng.choices(vocab, k=n + 3))

    def test_all_pilot_counts(self):
        chars = set("01ক্ষ্মজগ ")
        examples = ["", '"', "০১২", "012", "ক্ষ্ম ১ ", "ক্ষ্ম ০১", "শ্রুতি", "গো", "গো",
                    "ফ্\u200dলা ৷", "ফ্লা।", "r1", "অন্য", "অর্থ", "দ্রব্য", "“ক” ।"]
        for ref, hyp in product(examples, repeat=2):
            a, b = m._parse(ref), m._parse(hyp)
            result = m.measure(a, b, chars)
            self.assertEqual(dict(result), dict(pilot.measure(ref, hyp, chars)))
            control = pilot.measure(ref, ref, chars)
            changes = m._changes(a, b, control, result)
            prior = pilot.transitions(ref, hyp, control, result)
            self.assertEqual({k: changes[k] for k in prior}, dict(prior))


class GeometryTests(unittest.TestCase):
    def test_maximum_cardinality_inversions_and_no_detections(self):
        a, b = box(), box(10)
        page, layout = records(0, [(a,0,0,True), (b,1,1,False)], [(box(w=20),2), (a,0)])
        plan = m.prepare([page], [layout])
        self.assertEqual(plan.matches["v3"], (((0,1), (1,0)),))
        v3 = plan.geometry["v3"]
        self.assertEqual((v3["matched"], v3["inversions"], v3["ordered_pages"]), (2,1,0))
        self.assertEqual((v3["min_iou"], v3["mean_iou"]), (.5,.75))
        self.assertEqual(plan.geometry["direct"]["ordered_pages"], 1)
        v5 = plan.geometry["v5"]
        self.assertEqual((v5["missed"], v5["strict_missed"], v5["extra"]), (2,1,0))
        self.assertIsNone(v5["mean_iou"])
        self.assertIsNone(v5["min_iou"])

    def test_unclipped_continuous_boundary(self):
        page, layout = records(7, [(box(),0,0,False)], [(box(-10, w=20),1)], [(box(-10.1, w=20.1),2)])
        plan = m.prepare([page], [layout])
        self.assertEqual(plan.geometry["v3"]["mean_iou"], .5)
        self.assertEqual(plan.geometry["v3"]["outside"], 1)
        self.assertEqual(plan.geometry["v5"]["matched"], 0)
        self.assertEqual(plan.geometry["v5"]["extra"], 1)

    def test_sum_iou_and_exact_order_requires_no_extra(self):
        page, layout = records(0, [(box(),0,0,False)], [(box(1),1), (box(),0)])
        plan = m.prepare([page], [layout])
        self.assertEqual(plan.matches["v3"][0], ((1,0),))
        self.assertEqual(plan.geometry["v3"]["ordered_pages"], 0)


class RecognitionTests(unittest.TestCase):
    def test_synthetic_group_and_slot_totals(self):
        # Mirrored denominators only. Invent the page sizes, wording, geometry and reuse pattern.
        pages, layouts, lines, obs = [], [], [], {}

        def slot(s):
            index = len(obs)
            obs[512, index] = s
            return index

        for p, size in enumerate([22]*16 + [21]*15 + [17,18]):
            direct, older, newer = [], [], []
            for j in range(size):
                i = len(lines)
                strict = i < 531 or 667 <= i < 700
                target = "ক্ষ ০১"
                lines.append((p%8, strict, target))
                q = box(y=12*j)
                direct.append((q, slot(target), i, strict))
                older.append((q, slot("ক্ষ 01")))
                newer.append((q, slot(target)) if i < 91 else older[-1])
            for _ in range({31: 1, 32: 3}.get(p, 0)):
                direct.append((box(y=12*len(direct)), slot(""), None, None))
            page, layout = records(p, direct, older, newer)
            page.update(group=p%8, height=300)
            pages.append(page)
            layouts.append(layout)
        plan = m.prepare(pages, layouts)
        self.assertEqual(len(plan.slots), 1499)
        self.assertEqual(plan.geometry["direct"]["ref"], 706)
        self.assertEqual(plan.geometry["v5"]["unlabelled_missed"], 4)
        refs = reference(*lines)
        report = m.score(plan, refs, obs, [row.text for row in refs.lines])
        for r in report["routes"].values():
            self.assertEqual([r[c]["total"]["n"] for c in m.CUTS], [31,702,564])
            self.assertEqual(r["pages"]["total"]["ref_lines"], 667)
            self.assertTrue(all(f["n"] > 0 for f in r["pages"]["folders"]))
        delta = report["paired"]["v5_minus_v3"]["all"]["total"]
        self.assertEqual((delta["exact_gained"], delta["digits_ok_gained"], delta["value_ok_gained"]), (91,91,0))

    def test_unlabelled_cannot_rescue_a_miss_or_earn_blank_credit(self):
        a, u = box(), box(y=20)
        page, layout = records(7, [(a,0,0,True), (u,1,None,None)], [(u,1)], [(a,0), (u,2)])
        plan = m.prepare([page], [layout])
        self.assertEqual(plan.geometry["v3"]["unlabelled_matched"], 1)
        self.assertEqual(plan.geometry["v3"]["labelled_missed"], 1)
        refs = reference((7,True,"ক"))
        report = m.score(plan, refs, outputs("ক", "ক", ""), ["ক"])
        self.assertEqual(report, m.score(plan, refs, outputs("ক", "9", "খ"), ["ক"]))
        for route, data in report["routes"].items():
            self.assertEqual(data["pages"]["total"]["n"], 0)
            self.assertEqual(data["strict"], data["all"])
            total = data["all"]["total"]
            self.assertEqual(total["n"], 1)
            self.assertEqual(total["exact"], int(route != "v3"))
            self.assertEqual(total["forced"], int(route == "v3"))
            self.assertEqual(total["g_err"], int(route == "v3"))
        with self.assertRaises(ValueError):
            m.score(plan, refs, outputs("ক", "ক"), ["ক"])

    def test_matched_empty_vs_unsupported_and_missed(self):
        a, b = box(), box(y=20)
        page, layout = records(3, [(a,0,0,True), (b,0,1,False)], [(a,None), (b,0)])
        plan = m.prepare([page], [layout])
        self.assertEqual(plan.geometry["v3"]["unsupported_matched"], 1)
        refs = reference((3,True,""), (3,False,"খ"))
        report = m.score(plan, refs, outputs(""), ["", ""])
        for route in ("direct", "jpeg", "v3", "v5"):
            c = report["routes"][route]["all"]["total"]
            self.assertEqual((c["n"], c["empty_output"], c["empty_on_nonempty"], c["g_err"]), (2,2,1,1))
            self.assertEqual(c["matched_empty"] + c["forced"], 2)
            self.assertEqual(c["missed"], 2 if route == "v5" else 0)
            self.assertEqual(c["unsupported"], int(route == "v3"))
            for key in ("literal", "nfc", "exact"):
                self.assertEqual(c[key], int(route in ("direct","jpeg")))
        self.assertEqual(report["routes"]["v5"]["pages"]["total"]["no_crops"], 1)
        pair = report["paired"]["v3_minus_direct"]["strict"]["total"]
        self.assertEqual((pair["exact_lost"], pair["changed_raw"], pair["tied_g"]), (1,0,1))

    def test_page_order_extras_folder_pairing_and_scripts(self):
        a, b, e = box(), box(y=20), box(y=40)
        p, x = records(0, [(a,0,1,True), (b,1,0,False)], [(b,1), (e,2), (a,0)], [(a,0), (b,1)])
        q, y = records(7, [(a,3,2,True)], [(a,4)], [(a,3)])
        plan = m.prepare([p,q], [x,y])
        refs = reference((0,False,"খ"), (0,True,"ক"), (7,True,"ক্ষ ০১"))
        obs = outputs("ক", "খ", "EXTRA7", "ক্ষ ০১", "ক্ষ 01")
        report = m.score(plan, refs, obs, ["খ", "ক", "ক্ষ ০১"])
        v3 = report["routes"]["v3"]
        self.assertEqual(v3["all"]["folders"][0]["exact"], 2)
        self.assertEqual(v3["strict"]["total"]["n"], 2)
        self.assertEqual(v3["pages"]["folders"][7]["script_only"], 1)
        self.assertEqual(v3["pages"]["total"]["value_ok"], 1)
        self.assertEqual(v3["pages"]["total"]["digits_ok"], 0)
        self.assertEqual(v3["pages"]["total"]["conj_ok"], 1)
        expected = pilot.measure("ক খ", "খ EXTRA7 ক", refs.characters)
        counts = v3["pages"]["folders"][0]
        self.assertEqual({k: counts[k] for k in expected}, dict(expected))
        self.assertEqual((counts["extra"], counts["extra_nonempty"], counts["invented_digits"]), (1,1,1))
        self.assertEqual(len(report["paired"]), 6)
        pair = report["paired"]["v5_minus_v3"]["pages"]["total"]
        self.assertEqual((pair["exact_gained"], pair["fewer_g"], pair["changed_script_only"]), (2,2,1))
        pair = report["paired"]["v3_minus_jpeg"]["pages"]["total"]
        self.assertEqual(pair["exact_lost"], 2)
        for stats in [*report["routes"].values(), *report["paired"].values()]:
            for cut in stats.values():
                self.assertEqual(len(cut["folders"]), 8)
                total = Counter()
                for folder in cut["folders"]:
                    total.update(folder)
                    self.assertTrue(all(type(n) is int for n in folder.values()))
                self.assertEqual(total, cut["total"])
        encoded = json.dumps((report, plan.geometry), allow_nan=False, ensure_ascii=False)
        for forbidden in ("EXTRA7", "ক্ষ", p["id"], q["id"]):
            self.assertNotIn(forbidden, encoded)

    def test_normalize_only_after_join(self):
        a, b = box(), box(y=20)
        p, x = records(2, [(a,0,0,True), (b,1,1,True)], [(a,2)])
        refs = reference((2,True,"A<q"), (2,True,"t>B"))
        report = m.score(m.prepare([p],[x]), refs, outputs("A<q", "t>B", "AB"), ["A<q", "t>B"])
        c = report["routes"]["v3"]["pages"]["total"]
        self.assertEqual((c["g_ref"], c["exact"], c["literal"], c["missed"]), (2,1,0,1))
        self.assertEqual(report["routes"]["v3"]["all"]["total"]["exact"], 0)

    def test_reject_linkage_and_coverage_changes(self):
        p, x = records(0, [(box(),0,0,True), (box(y=20),1,1,True)])
        for change in ("index", "complete", "ordinal", "direct", "id"):
            page, layout = deepcopy((p, x))
            if change == "index":
                page["lines"][0]["index"] = 1
            elif change == "complete":
                page["complete"] = False
            elif change == "ordinal":
                page["lines"][0]["ordinal"] = 2
            elif change == "direct":
                layout["routes"]["direct"]["crops"][0]["quad"] = box(1)
            else:
                layout["id"] = "other"
            with self.assertRaises(ValueError):
                m.prepare([page], [layout])
        plan = m.prepare([p],[x])
        refs = reference((0,True,""), (0,True,"খ"))
        for obs in (outputs(""), outputs("","খ",""), outputs("",None)):
            with self.assertRaises(ValueError):
                m.score(plan, refs, obs, ["", "খ"])
        with self.assertRaises(ValueError):
            m.score(plan, refs, outputs("", "খ"), [""])
        with self.assertRaises(ValueError):
            m.score(plan, reference((0,False,""), (0,True,"খ")), outputs("", "খ"), ["", "খ"])
        with self.assertRaises(ValueError):
            m.score(plan, pilot.References("", refs.lines[::-1]), outputs("", "খ"), ["", "খ"])


if __name__ == "__main__":
    unittest.main()
