"""Purely invented readings and rectangles. No data or decoder access."""
from copy import deepcopy
import json
import unittest

import numpy as np

if __package__:
    from . import hand_margin_metrics79 as study
    from .test_hand_margin_geometry79 import record, roster
else:
    import hand_margin_metrics79 as study
    from test_hand_margin_geometry79 import record, roster


TARGET = "মূল্য ৫"
OTHER = "মূল্য 5"


def row(box, text=TARGET, markers=0):
    bucket = study.width(box)[1]
    return dict(text=text if bucket else "", bucket=bucket, markers=markers)


def invented(records, boxes):
    refs = {tuple(link): TARGET for r in records for link in r["links"] if link}
    readings = {k: [[row(box, TARGET if k in ("direct", "learned") else OTHER)
                     for box in page] for page in pages] for k, pages in boxes.items()}
    return refs, readings


class Score(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        records, boxes = roster()
        for page in boxes["learned"]:
            for box in page:
                box[2] += 1
        cls.result = study.score(records, boxes, *invented(records, boxes))

    def test_primary_digits_and_controls(self):
        result = self.result
        self.assertTrue(all(result["gates"].values()))
        self.assertEqual(result["primary"], result["paired"]["learned-base"]["lines"]["rates"]["ger"])
        self.assertEqual(result["primary"], dict(n=5620, before=1405, after=0, delta=-1405, delta_pp=-25,
                                                 interval_pp=[-25, -25], undefined_draws=0))
        self.assertEqual(result["routes"]["base"]["lines"]["percent"]["digit_script"], 0)
        self.assertEqual(result["routes"]["base"]["lines"]["percent"]["digit_value"], 100)
        for name in ("learned-base", "learned-median", "direct-base"):
            cuts = result["paired"][name]
            for key in ("exact_gained", "changed_digits", "changed_script_only", "digits_ok_gained"):
                self.assertEqual(cuts["lines"]["total"][key], 1405)
            for key in ("changed_values", "exact_lost", "value_ok_gained"):
                self.assertEqual(cuts["lines"]["total"][key], 0)
            self.assertEqual(cuts["pages"]["total"]["exact_gained"], 79)
        self.assertNotIn("crops", result["paired"]["direct-base"])
        self.assertEqual(result["paired"]["median-base"]["lines"]["rates"]["ger"]["interval_pp"], [0, 0])
        self.assertEqual(result["routes"]["learned"]["lines"]["total"]["conj_ok"], 1405)

    def test_private_aggregate_has_no_examples_or_group_identifiers(self):
        raw = json.dumps(self.result, ensure_ascii=False, allow_nan=False)
        for token in (TARGET, OTHER, "folder_group", "image_sha256", "unseen_", "0"*64):
            self.assertNotIn(token, raw)
        for table in self.result["routes"]["learned"].values():
            self.assertEqual(len(table["folders"]), 20)
            self.assertEqual(sum(c["n"] for c in table["folders"]), table["total"]["n"])
            self.assertEqual(sum(table["breakdown"][k]["n"] for k in study.AXES), table["total"]["n"])

    def test_strict_gates(self):
        result = self.result
        for key in ("interval_pp", "undefined_draws"):
            primary = dict(result["primary"])
            primary[key] = [-5, 0] if key == "interval_pp" else 1
            checks = study._gates(result["geometry"], result["routes"], primary)
            self.assertFalse(checks["primary_supported"] or checks["advance"])
        for cut, field, test in (("pages", "g_err", "page_errors"), ("crops", "unsupported", "unsupported"),
                                 ("lines", "exact", "exact_lines")):
            tables = deepcopy(result["routes"])
            tables["learned"][cut]["total"][field] = 1
            tables["base"][cut]["total"][field] = 2 if field == "exact" else 0
            checks = study._gates(result["geometry"], tables, result["primary"])
            self.assertFalse(checks[test] or checks["advance"])

    def test_old_pairs_reused_after_crossing_extras_and_incomplete(self):
        records, boxes = roster()
        records[0]["boxes"][0][2] = 20
        for route in boxes.values():
            route[0][0][2] = 20
        boxes["learned"][0][0] = [15, 1, 25, 11]  # old partner, IoU 1/3 after correction
        for name in ("base", "learned", "median"):
            boxes[name][1].pop()
            boxes[name][2].append([40, 1, 60, 11])
            boxes[name][-1].append([40, 1, 60, 11])
        refs, readings = invented(records, boxes)
        readings["learned"][2][-1]["text"] = "৮"
        readings["learned"][-1][-1].update(text="কি ৮", markers=1)
        result = study.score(records, boxes, refs, readings)
        learned = result["routes"]["learned"]
        lines, pages, crops = (learned[cut]["total"] for cut in study.CUTS)
        self.assertEqual((lines["n"], lines["exact"], lines["below_iou50"]), (1404, 1404, 1))
        self.assertEqual((pages["n"], pages["exact"], pages["extra"], pages["missed"]), (79, 77, 2, 2))
        self.assertEqual((pages["extra_nonempty"], pages["markers"], crops["markers"]), (2, 0, 1))
        self.assertEqual((crops["n"], learned["crops"]["breakdown"]["incomplete"]["n"]), (1411, 18))
        self.assertEqual(result["routes"]["direct"]["lines"]["total"]["n"], 1404)
        paired = result["paired"]["learned-base"]
        self.assertEqual(paired["crops"]["breakdown"]["incomplete"]["changed_values"], 1)
        self.assertEqual(paired["crops"]["total"]["changed_values"], 2)
        self.assertEqual(paired["lines"]["total"]["changed_values"], 0)
        self.assertEqual(paired["pages"]["total"]["changed_values"], 1)
        self.assertTrue(result["gates"]["primary_supported"])
        self.assertFalse(result["gates"]["matched_iou50"] or result["gates"]["advance"])

    def test_opposing_support_changes_do_not_cancel(self):
        records, boxes = roster()
        records[0]["width"] = 900
        for r in (records[0]["boxes"], *(v[0] for v in boxes.values())):
            r[0][2] = r[1][2] = 326
            r[2][2] = 113
        boxes["base"][0][0][2] += 1
        boxes["learned"][0][1][2] += 1
        boxes["learned"][0][2][2] += 1
        refs, readings = invented(records, boxes)
        refs[(512, 1)] = '"'  # normalized empty, supported empty earns normalized exact
        readings["base"][0][1]["text"] = ""
        result = study.score(records, boxes, refs, readings)
        paired = result["paired"]["learned-base"]
        for cut in ("crops", "lines"):
            counts = paired[cut]["total"]
            self.assertEqual((counts["support_lost"], counts["support_gained"]), (1, 1))
            self.assertEqual((counts["bucket_changed"], counts["wider_bucket"], counts["bucket_switch"]), (3, 1, 1))
            self.assertEqual(paired[cut]["breakdown"]["landscape"]["support_lost"], 1)
        self.assertEqual(paired["lines"]["total"]["exact_lost"], 1)
        self.assertEqual(result["routes"]["learned"]["lines"]["total"]["forced"], 1)
        self.assertEqual(paired["crops"]["rates"]["unsupported"]["delta_pp"], 0)
        self.assertTrue(result["gates"]["unsupported"])


class Details(unittest.TestCase):
    def test_frozen_proposal_index_and_direct_reference_index(self):
        top, bottom = [0, 1, 20, 11], [0, 41, 20, 51]
        r = record([top, bottom], [[512, 1], [512, 2]])
        boxes = {m: [bottom, top] for m in study.METHODS}
        boxes["direct"] = [top, bottom]
        refs = {(512, 1): "১", (512, 2): "২"}
        pages = {m: [row(b, "১" if b == top else "২") for b in rects] for m, rects in boxes.items()}
        pairs = study.geometry.correspondence([r], {m: [b] for m, b in boxes.items()})[0]
        routes = {m: dict(lines=study._table("lines")) for m in study.METHODS}
        paired = {a+"-"+b: dict(lines=study._table("lines")) for a, b in study.CONTRASTS}
        study._lines(routes, paired, 0, r, pairs, boxes, pages, refs)
        for m in study.METHODS:
            self.assertEqual(routes[m]["lines"]["total"]["exact"], 2)
        self.assertEqual(paired["direct-base"]["lines"]["total"]["changed_values"], 0)

    def test_page_join_keeps_empty_entries_and_order(self):
        top, bottom = [0, 1, 20, 11], [0, 41, 20, 51]
        r = record([top, bottom], [[512, 1], [512, 2]])
        boxes = {k: [top, bottom] for k in study.METHODS}
        boxes["base"] = [top, [0, 21, 20, 31], bottom]
        boxes["median"] = [bottom, top]
        boxes["learned"] = []
        refs = {(512, 1): "৯", (512, 2): "৬"}
        raw = dict(base=["৯", "", "৬"], median=["৬", "৯"], learned=[], direct=["৯", "৬"])
        pages = {m: [row(b, t) for b, t in zip(boxes[m], raw[m], strict=True)] for m in study.METHODS}
        routes = {m: dict(pages=study._table("pages")) for m in study.METHODS}
        paired = {a+"-"+b: dict(pages=study._table("pages")) for a, b in study.CONTRASTS}
        study._page(routes, paired, 0, "portrait", r, boxes, pages, refs)
        base = routes["base"]["pages"]["total"]
        self.assertEqual((base["literal"], base["exact"], base["extra"], base["extra_nonempty"]), (0, 1, 1, 0))
        self.assertEqual(paired["median-base"]["pages"]["total"]["changed_values"], 1)
        self.assertEqual(routes["learned"]["pages"]["total"]["no_crops"], 1)
        self.assertEqual(routes["learned"]["pages"]["total"]["missed"], 2)

    def test_width_boundaries_and_validation(self):
        for wh, expected in (((993, 96), (496, 512)), ((995, 96), (498, 768)),
                             ((1520, 48), (1520, 1536)), ((1521, 48), (1521, None))):
            self.assertEqual(study.width([0, 0, *wh]), expected)
        normal, wide = [0, 0, 3, 7], [0, 0, 1900, 48]
        records = [record([normal, wide], [[512, 1], None], width=2000)]
        boxes = {k: [[normal, wide]] for k in study.METHODS}
        refs, reads = invented(records, boxes)
        study._validate(records, boxes, refs, reads)
        for index, updates in ((0, dict(markers=True)), (0, dict(markers=10)), (0, dict(bucket=512.0)),
                               (0, dict(text="\ud800")), (0, dict(extra=0)), (0, dict(bucket=768)),
                               (0, dict(text="x"*129)), (1, dict(text="1")), (1, dict(bucket=1536)),
                               (0, dict(bucket=None, text=""))):
            bad = deepcopy(reads)
            bad["base"][0][index].update(updates)
            with self.assertRaises(ValueError):
                study._validate(records, boxes, refs, bad)
        for bad in ({}, {(512, True): ""}, {**refs, (512, 2): ""}, {(512, 1): None}):
            with self.assertRaises(ValueError):
                study._validate(records, boxes, bad, reads)
        reads["base"][0].pop()
        with self.assertRaises(ValueError):
            study._validate(records, boxes, refs, reads)

    def test_bootstrap_uses_shared_sorted_groups_and_pooled_denominators(self):
        old, new = study._table("lines"), study._table("lines")
        for j in range(20):
            for table in (old, new):
                study._add(table, j, (), dict(n=j+1, count=(j % 3 if table is new else 0),
                                              rare=int(j == 3), none=0))
        rates = study._paired_rates(old, new, dict(usual=("count", "n"), rare=("rare", "rare"),
                                                   none=("none", "none")), study._weights())
        indices = np.random.Generator(np.random.PCG64(7901)).choice(20, size=(5000, 20))
        pooled = 100*(indices % 3).sum(1)/(indices+1).sum(1)
        self.assertEqual(rates["usual"]["interval_pp"], np.quantile(pooled, [.025, .975]).tolist())
        self.assertAlmostEqual(rates["usual"]["delta_pp"], 1900/210)
        self.assertEqual(rates["rare"]["undefined_draws"], int((~(indices == 3).any(1)).sum()))
        self.assertIsNone(rates["none"]["interval_pp"])
        self.assertIsNone(rates["none"]["delta_pp"])
        new["folders"][0]["n"] += 1
        with self.assertRaises(ValueError):
            study._paired_rates(old, new, dict(broken=("count", "n")), study._weights())


if __name__ == "__main__":
    unittest.main()
