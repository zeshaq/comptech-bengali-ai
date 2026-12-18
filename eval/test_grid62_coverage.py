"""Pre-recognition geometry checks using only invented, in-memory polygons."""
from copy import deepcopy
import json
from random import Random
import unittest

import grid62_coverage as g
from test_grid62_metrics import observation, quad, records, source


def example(view="grid", method="closed", control="columns"):
    page = source(view, control=control)
    route, _ = observation(page, method)
    return page, route


def report(p, r, name="closed"):
    return g.coverage(p, r, name)[0]


class Polygons(unittest.TestCase):
    def test_equal_edges_and_rotated_tolerance(self):
        eps = g.TOLERANCE
        for angle in (0., -1.5, 1.5, 5.3, -6.5):
            a = quad([0, 0, 200, 50], angle)
            for shift in (0., eps*.7, eps*1.4):
                b = quad([20, 5, 200+shift, 45], angle)
                self.assertEqual(g.inside(a, b), shift < eps)
                c = quad([200-shift, 8, 230, 42], angle)
                self.assertEqual(g._overlap(a, c), shift > eps)
                self.assertEqual(g._overlap(c, a), shift > eps)
            self.assertTrue(g._overlap(a, a))
            self.assertFalse(g._overlap(a, quad([200, 50, 220, 55], angle)))

    def test_separating_axes_against_independent_geometry(self):
        rng = Random(6203)
        for _ in range(160):
            x, y = rng.uniform(-70, 70), rng.uniform(-30, 30)
            a = quad([0, 0, 60, 20], rng.uniform(-6, 6))
            b = quad([x, y, x+41, y+14], rng.uniform(-6, 6))
            # Polygon clipping is independent of the projection-overlap test.
            fraction = g.study.iou(a, b)
            if not 0 < fraction < .0001:
                self.assertEqual(g._overlap(a, b), fraction > 0)
                self.assertEqual(g._overlap(b, a), fraction > 0)
        # Their axis-aligned bounding boxes intersect, their actual quads do not.
        self.assertFalse(g._overlap(quad([0, 0, 200, 4], 4), quad([0, 6, 200, 10], 4)))

    def test_projected_footprint_wins_over_rounded_detector(self):
        for view in ("grid", "tilt"):
            p, r = example(view)
            c = r["crops"][0]
            c["poly"] = quad([0, 0, 2, 2])
            self.assertEqual(report(p, r)["words"]["unique"], 10)
            for offset, count in ((.00008, 10), (.00012, 9)):
                c["actual"] = quad([28+offset, 49, 78, 61], p["angle"])
                x = report(p, r)
                self.assertEqual(x["words"]["unique"], count)
                self.assertEqual(x["words"]["partial_only"], 10-count)
                self.assertEqual(x["words"]["unreached"], 0)

    def test_malformed_inputs_rejected(self):
        p, r = example()
        for patch in (dict(id=""), dict(actual=quad([10, 0, 10, 5])),
                      dict(actual=quad([0, 0, 12, 3])[::-1]),
                      dict(actual=[[0, 0], [2, 0], [2, float("inf")], [0, 1]]),
                      dict(cell=[True, 1]), dict(span=[1, 0]), dict(part=False)):
            variant = deepcopy(r)
            variant["crops"][0].update(patch)
            with self.assertRaises(ValueError):
                report(p, variant)
        with self.assertRaises(ValueError):
            report(p, r, "other")


class Reach(unittest.TestCase):
    def test_perfect_coverage_and_distinct_cost(self):
        p, r = example("both")
        x = report(p, r)
        self.assertEqual((x["words"]["ref"], x["words"]["unique"], x["digits"]["included"]), (14, 14, 4))
        self.assertEqual((x["lines"]["clean_geometry"], x["lines"]["routed"]), (7, 7))
        self.assertEqual((x["cells"]["clean_geometry"], x["cells"]["routed"]), (4, 4))
        self.assertEqual((x["activity"]["calls"], x["activity"]["page_distinct_images"]), (7, 6))
        self.assertTrue(all(x["pages"].values()))
        for role in ("wrapped", "spanning", "repeated", "surroundings"):
            self.assertEqual(x["roles"][role]["lines"]["ref"], 1 if role == "spanning" else 2)

    def test_no_calls_is_not_success(self):
        p, r = example()
        r["crops"] = []
        x = report(p, r)
        self.assertEqual((x["words"]["missing"], x["words"]["unreached"], x["lines"]["unreached"]), (10, 10, 5))
        self.assertEqual((x["cells"]["occupied_unreached"], x["tags"]["missing"]), (4, 5))
        self.assertFalse(any(x["pages"].values()))

    def test_two_words_in_separate_crops_and_partial_cuts(self):
        for view in ("grid", "tilt"):
            p, r = example(view)
            crops = r["crops"]
            crops.insert(0, deepcopy(crops[0]))

            def split(left, right):
                for c, box in zip(crops, (left, right)):
                    c["actual"] = quad(box, p["angle"])
                return report(p, r)

            x = split([26, 47, 50, 63], [52, 47, 80, 63])
            self.assertEqual((x["words"]["unique"], x["lines"]["split_separate"], x["lines"]["intact"]),
                             (10, 1, 4))
            self.assertTrue(x["pages"]["all_unique"])
            self.assertFalse(x["pages"]["all_intact"])
            x = split([27, 47, 39, 63], [39, 47, 80, 63])
            self.assertEqual((x["words"]["missing"], x["words"]["partial_only"], x["words"]["shared_reach"]),
                             (1, 1, 1))
            self.assertEqual((x["lines"]["split_clipped"], x["lines"]["split_separate"],
                              x["lines"]["partial_only"]), (1, 0, 0))
            x = split([28, 49, 34, 61], [40, 49, 48, 61])
            self.assertEqual((x["words"]["partial_only"], x["words"]["unreached"]), (1, 1))
            self.assertEqual((x["crops"]["partial_only"], x["lines"]["partial_only"]), (2, 1))
            self.assertEqual(x["lines"]["split_clipped"], 1)

    def test_duplicate_reach_and_partial_extra(self):
        p, r = example()
        r["crops"].append(deepcopy(r["crops"][0]))
        x = report(p, r)
        self.assertEqual((x["words"]["multiple"], x["words"]["unique"], x["words"]["full_inclusions"]),
                         (2, 8, 12))
        self.assertEqual((x["lines"]["split_intact"], x["lines"]["multiple_intact"]), (1, 1))
        self.assertEqual((x["tags"]["collisions"], x["tags"]["extra"], x["tags"]["wrong"]), (1, 1, 0))
        self.assertEqual((x["tags"]["repeated_tags"], x["tags"]["duplicate_tags"]), (1, 1))
        r["crops"][-1]["span"] = [1, 1]
        tags = report(p, r)["tags"]
        self.assertEqual((tags["collisions"], tags["duplicate_tags"], tags["wrong_span"]), (1, 0, 1))
        self.assertEqual((x["pages"]["all_included"], x["pages"]["all_unique"]), (1, 0))
        r["crops"][-1]["actual"] = quad([30, 49, 39, 59])
        x = report(p, r)
        self.assertEqual((x["words"]["unique"], x["words"]["one_clean"], x["words"]["partial_links"]),
                         (10, 9, 1))
        self.assertEqual((x["lines"]["split_intact"], x["lines"]["multiple_intact"]), (1, 0))
        self.assertEqual((x["pages"]["all_unique"], x["pages"]["ordered_geometry"]), (1, 0))

    def test_merges_across_anchors_roles_and_complete_lines(self):
        p, r = example()
        r["crops"][0]["actual"] = quad([26, 47, 280, 63])
        del r["crops"][1]
        x = report(p, r)
        self.assertEqual((x["words"]["unique"], x["lines"]["intact"], x["lines"]["merged"]), (10, 5, 2))
        self.assertEqual((x["crops"]["merged_intact_lines"], x["crops"]["crossed_anchors"],
                          x["crops"]["crossed_roles"]), (1, 1, 0))
        self.assertEqual(x["tags"]["wrong_destination"], 1)
        p, r = example("surround")
        r["crops"][0]["actual"] = quad([26, 6, 199, 55])
        x = report(p, r)
        self.assertEqual((x["crops"]["merged"], x["crops"]["merged_full_words"],
                          x["crops"]["crossed_roles"]), (1, 0, 1))
        self.assertEqual(x["roles"]["title"]["lines"]["merged"], 1)

    def test_no_reach_through_word_gap(self):
        p, r = example()
        r["crops"].append(dict(id="extra", actual=quad([48, 50, 58, 60])))
        x = report(p, r)
        self.assertEqual((x["crops"]["no_word"], x["lines"]["split"], x["cells"]["over_count"]), (1, 0, 1))
        self.assertTrue(x["pages"]["all_unique"])
        self.assertFalse(x["pages"]["ordered_geometry"])


class Routing(unittest.TestCase):
    def test_untagged_geometry_and_inferred_baseline_tags(self):
        p, r = example("surround", "v5")
        x = report(p, r, "v5")
        self.assertEqual((x["lines"]["clean_geometry"], x["lines"]["routed"]), (7, 2))
        self.assertEqual((x["tags"]["untagged_body"], x["tags"]["wrong"], x["tags"]["extra"]), (5, 0, 0))
        self.assertEqual((x["pages"]["ordered_geometry"], x["pages"]["ordered_route"]), (1, 0))
        # Compare identical baseline and deferred tags with implicit defaults.
        r["crops"][2]["cell"] = [0, 2]
        for method in g.METHODS:
            x = report(p, r, method)
            self.assertEqual((x["tags"]["present"], x["tags"]["incomplete"], x["tags"]["wrong"]), (1, 0, 0))
        r["active"] = True
        x = report(p, r, "small")
        self.assertEqual((x["tags"]["present"], x["tags"]["incomplete"], x["tags"]["wrong"]), (0, 1, 0))
        self.assertEqual(x["lines"]["clean_geometry"], 7)

    def test_partial_wrong_and_extra_declarations(self):
        p, r = example()
        for mutation, key in ((dict(span=[1, 1]), "wrong_span"), (dict(part=1), "wrong_part"),
                              (dict(cell=[9, 1]), "unknown_anchor"), (dict(cell=[1, 1]), "empty_anchor")):
            variant = deepcopy(r)
            variant["crops"][0].update(mutation)
            x = report(p, variant)
            self.assertEqual((x["tags"][key], x["tags"]["wrong"], x["tags"]["extra"], x["tags"]["missing"]),
                             (1, 1, 1, 1))
            self.assertEqual((x["pages"]["ordered_geometry"], x["pages"]["ordered_route"]), (1, 0))
        c, d = r["crops"][1:3]
        c["part"], d["part"] = d["part"], c["part"]
        x = report(p, r)
        self.assertEqual((x["tags"]["extra"], x["tags"]["wrong_destination"], x["tags"]["off_target"]),
                         (0, 2, 2))
        self.assertEqual((x["tags"]["wrong_anchor"], x["tags"]["wrong_part"]), (0, 2))
        self.assertEqual((x["cells"]["clean_geometry"], x["cells"]["routed"]), (4, 3))

    def test_escaped_cell_and_exterior_tag(self):
        p, r = example("surround")
        r["crops"][1]["actual"] = quad([18, 47, 83, 66])
        x = report(p, r)
        self.assertEqual((x["lines"]["isolated"], x["lines"]["escaped"], x["tags"]["outside_cell"]), (7, 1, 1))
        self.assertEqual((x["pages"]["all_included"], x["pages"]["ordered_geometry"]), (1, 0))
        p, r = example("surround")
        r["crops"][0]["part"] = 0
        x = report(p, r)
        self.assertEqual((x["tags"]["outside_tagged"], x["roles"]["title"]["lines"]["wrong_tag"]), (1, 1))
        self.assertEqual((x["roles"]["footer"]["lines"]["routed"], x["pages"]["ordered_route"]), (1, 0))
        p, r = example("surround")
        r["crops"][0]["actual"] = quad([140, 6, 199, 43])
        self.assertEqual(report(p, r)["lines"]["outside_intrusion"], 1)

    def test_empty_geometry_and_claims_independent(self):
        p, r = example("tilt")
        r["crops"].append(dict(id="extra", actual=quad([135, 130, 146, 151], p["angle"])))
        x = report(p, r)
        self.assertEqual((x["cells"]["empty_intruded"], x["cells"]["empty_tagged"],
                          x["cells"]["empty_untagged_intrusion"], x["cells"]["empty_containing_crop"]), (1, 0, 1, 1))
        r["crops"].pop()
        r["crops"][1]["cell"] = [1, 1]
        x = report(p, r)
        self.assertEqual((x["cells"]["empty_tagged"], x["cells"]["empty_intruded"],
                          x["cells"]["empty_tag_without_intrusion"]), (1, 0, 1))
        p, r = example()
        r["cells"][3]["count"] = 1
        x = report(p, r)
        self.assertEqual((x["inventory"]["empty_declared_fills"], x["tags"]["empty_anchor"]), (1, 0))
        self.assertEqual((x["pages"]["ordered_geometry"], x["pages"]["ordered_route"]), (1, 0))

    def test_order_and_inventory(self):
        p, r = example("grid", "small")
        x = report(p, r, "small")
        self.assertEqual((x["pages"]["ordered_route"], x["pages"]["inventory_proved"]), (1, 0))
        r["crops"].reverse()
        x = report(p, r, "small")
        self.assertEqual((x["lines"]["clean_geometry"], x["pages"]["ordered_geometry"]), (5, 0))
        self.assertEqual((x["cells"]["clean_geometry"], x["cells"]["routed"]), (3, 3))
        p, r = example()
        r["cells"][0]["quad"] = r["cells"][4]["quad"]
        x = report(p, r)
        self.assertEqual((x["pages"]["ordered_route"], x["pages"]["inventory_proved"]), (1, 0))

    def test_blank_absence_and_control_flags(self):
        p, r = example("control", control="blank")
        x = report(p, r)
        self.assertFalse(any(x["pages"].values()))
        self.assertEqual((x["activity"]["blank_zero_calls"], x["activity"]["false_label_pages"]), (1, 0))
        r["crops"] = [dict(id="unused", actual=quad([9, 10, 50, 60]), cell=[1, 1])]
        x = report(p, r)
        self.assertEqual((x["activity"]["blank_zero_calls"], x["activity"]["false_label_pages"],
                          x["crops"]["no_word"], x["tags"]["outside_tagged"]), (0, 1, 1, 1))
        p, r = example("control_tilt")
        r["structural"] = True
        x = report(p, r)
        self.assertEqual((x["activity"]["false_declaration"], x["pages"]["ordered_geometry"],
                          x["pages"]["ordered_route"]), (1, 1, 0))

    def test_16_logical_calls_no_truncation(self):
        for n in (16, 17):
            p, r = example("control")
            line = p["lines"][0]
            p.update(lines=[deepcopy(line) for _ in range(n)], height=50*n+60)
            r["crops"] = []
            for j, ref in enumerate(p["lines"]):
                def shift(q):
                    return [[x, y+50*j] for x, y in q]
                ref["quad"] = shift(ref["quad"])
                ref["words"] = [shift(q) for q in ref["words"]]
                r["crops"].append(dict(id="same", actual=ref["quad"]))
            x = report(p, r)
            self.assertEqual((x["activity"]["page_distinct_images"], x["activity"]["calls"]), (1, n))
            self.assertEqual((x["activity"]["over_limit"], x["words"]["unique"]), (int(n > 16), 2*n))
            self.assertEqual((x["pages"]["ordered_geometry"], x["pages"]["ordered_geometry16"]), (1, int(n == 16)))


class Study(unittest.TestCase):
    def test_complete_sources_and_paired_identity(self):
        data = records()
        for item in data:
            # A method's OCR values must never be dereferenced.
            item["lines"] = {m: object() for m in g.METHODS}
        data[1]["routes"]["small"]["crops"].pop(0)
        data[2]["routes"]["closed"]["crops"][0].update(cell=[0, 0], span=[1, 1], part=2)
        original = deepcopy(data[1]["routes"])
        out = g.score(data)
        self.assertEqual(original, data[1]["routes"])
        self.assertEqual((out["sources"], out["limit"], out["tolerance_px"]), (32, 16, .0001))
        groups = out["groups"]
        self.assertEqual(groups["all"]["v5"]["activity"]["calls"], 864)
        self.assertEqual(groups["all"]["small"]["activity"]["calls"], 863)
        self.assertEqual(groups["blank"]["closed"]["activity"]["blank_zero_calls"], 16)
        self.assertEqual(groups["tables"]["small"]["calls_per_page"], {"4": 1, "5": 63, "7": 64})
        self.assertEqual(groups["tables"]["v5"]["words"]["included"], 1536)
        pair = groups["tables"]["paired"]["small-v5"]
        self.assertEqual((pair["included_words"]["lost"], pair["cost"]["saved"]), (2, 1))
        self.assertEqual(pair["cell_clean_geometry_lines"]["n"], 640)
        self.assertEqual(groups["surround"]["paired"]["closed-small"]["title_routed_lines"]["lost"], 1)
        axes = out["axes"]["small"]
        self.assertEqual(axes["tilt"]["included_words"]["lost"], 2)
        self.assertEqual(axes["control_tilt"]["included_words"]["both"], 96)
        self.assertEqual(axes["surround_tilted"]["included_words"]["gained"], 2)
        effects = axes["interaction"]
        self.assertEqual((effects["included_words"]["n"], effects["included_words"]["delta"]), (320, 2))
        self.assertNotIn("title_included_words", effects)
        encoded = json.dumps(out, ensure_ascii=False, allow_nan=False)
        for secret in ("private-", "শহর", "০9", "id-1-surround", "synthetic-private-answer"):
            self.assertNotIn(secret, encoded)

    def test_damaged_pairs_fail(self):
        data = records()
        for rows in (data[:-1], data+[data[1]]):
            with self.assertRaises(ValueError):
                g.score(rows)
        data[2]["page"]["lines"][1]["ref"] = "different fixture"
        with self.assertRaises(ValueError):
            g.score(data)


if __name__ == "__main__":
    unittest.main()
