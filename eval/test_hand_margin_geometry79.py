"""Synthetic rectangles, links and image keys only. No image or model access."""
from copy import deepcopy
import json
import unittest

if __package__:
    from . import hand_margin_geometry79 as study
else:
    import hand_margin_geometry79 as study


def record(boxes, links, page=0, width=100, height=768):
    return dict(width=width, height=height, folder_group=41+page % 20, boxes=boxes, links=links,
                image_sha256=f"{page:064x}")


def sample(row, base, learned, median=None):
    records = [row]
    routes = dict(base=[base], learned=[learned], median=[median if median is not None else base],
                  direct=[row["boxes"]])
    study._validate(records, routes, full=False)
    return study._report(records, routes)


def roster():
    records = []
    idx = 0
    for p in range(80):
        boxes = [[10, 1+30*j, 30, 11+30*j] for j in range(18 if p < 50 else 17)]
        links = [[512, i] if i < 1405 else None for i in range(idx, idx+len(boxes))]
        idx += len(boxes)
        records.append(record(boxes, links, page=p))
    return records, {method: [deepcopy(r["boxes"]) for r in records] for method in study.METHODS}


class Paired(unittest.TestCase):
    def test_normalization_uses_original_height_and_keeps_unlinked(self):
        box = [0, 0, 10, 12]
        result = sample(record([box], [None]), [[0, 2, 10, 10]], [[0, 1, 10, 11]])
        fixed = result["fixed"]
        self.assertEqual(fixed["base"]["all"]["mae"], .125)
        self.assertEqual(fixed["learned"]["unlinked"]["signed"],
                         dict(left=0, top=-1/8, right=0, bottom=1/8))
        self.assertEqual(fixed["learned"]["edge"]["absolute"]["top"], 1/8)
        self.assertEqual(fixed["learned"]["all"]["mae"], 1/16)
        self.assertEqual(fixed["learned"]["all"]["mean_iou"], 10/12)
        self.assertIsNone(fixed["base"]["linked"]["mae"])
        self.assertEqual(fixed["direct"]["all"]["exact_boxes"], 1)
        self.assertEqual(result["exposure"]["baseline_unlinked_matches"], 1)
        events = result["comparisons"]["learned-base"]
        self.assertEqual(events["iou75"]["references"]["gained"], 1)
        self.assertEqual(events["fixed"]["unlinked"]["iou75"]["gained"], 1)
        self.assertTrue(result["gates"]["geometry_pass"])

    def test_old_pairs_versus_already_eligible_reassignments(self):
        first, second = [0, 0, 10, 10], [2, 0, 12, 10]
        row = record([first, second], [[512, 9], None], height=24)
        result = sample(row, [first, second], [second, first])
        changes = result["comparisons"]["learned-base"]
        for name in ("references", "proposals"):
            self.assertEqual(changes["iou50"][name]["reassigned"], 2)
            self.assertEqual(changes["iou50"][name]["gained"], 0)
        self.assertEqual(changes["iou50"]["pairs"]["gained_already_eligible"], 2)
        self.assertEqual(changes["iou50"]["pairs"]["lost_still_eligible"], 2)
        self.assertEqual(changes["iou75"]["pairs"]["gained_crossing"], 2)
        self.assertEqual(changes["iou75"]["pairs"]["lost_crossing"], 2)
        self.assertEqual(changes["iou75"]["complete_pages"]["retained"], 1)
        self.assertEqual(changes["iou50"]["ordered_pages"]["lost"], 1)
        self.assertEqual(changes["fixed"]["all"]["iou75"]["lost"], 2)
        self.assertEqual(changes["fixed"]["linked"]["iou75"]["lost"], 1)
        self.assertEqual(result["fixed"]["learned"]["close"]["n"], 2)
        self.assertEqual(result["fixed"]["learned"]["landscape"]["iou75"], 0)
        self.assertEqual(result["routes"]["learned"]["iou75"]["inversions"], 1)
        self.assertEqual(result["gates"], dict(matched_iou50=True, matched_iou75=True,
                                             ordered_iou50=False, geometry_pass=False))

    def test_fresh_recovery_does_not_replace_original_linked_match(self):
        top, bottom = [0, 0, 10, 10], [0, 20, 10, 30]
        shift1, shift2 = [5, 0, 15, 10], [5, 20, 15, 30]
        result = sample(record([top, bottom], [[512, 0], None]), [top, shift2], [shift1, bottom],
                        median=[shift1, shift2])
        changes = result["comparisons"]["learned-base"]
        self.assertEqual(changes["iou50"]["references"]["gained"], 1)
        self.assertEqual(changes["iou50"]["references"]["lost"], 1)
        self.assertEqual(changes["iou50"]["breakdown"]["linked"]["lost"], 1)
        self.assertEqual(changes["iou50"]["breakdown"]["unlinked"]["gained"], 1)
        self.assertEqual(changes["fixed"]["linked"]["iou50"]["lost"], 1)
        self.assertEqual(changes["fixed"]["unlinked"]["n"], 0)
        self.assertEqual(result["fixed"]["learned"]["all"]["mean_iou"], 1/3)
        self.assertEqual(result["comparisons"]["learned-median"]["iou50"]["references"]["gained"], 1)
        self.assertEqual(result["comparisons"]["median-base"]["iou50"]["references"]["lost"], 1)
        self.assertTrue(result["gates"]["geometry_pass"])  # Net gates are not a reading recommendation.

    def test_threshold_ties_duplicate_predictions_and_reference_index(self):
        line, missed = [0, 0, 12, 12], [0, 40, 12, 52]
        half, three_quarters = [0, 0, 6, 12], [0, 0, 9, 12]
        row = record([missed, line], [None, [512, 1]])
        routes = dict(base=[[half, half]], median=[[half, half]], learned=[[half, three_quarters]],
                      direct=[[missed, line]])
        self.assertEqual(study.correspondence([row], routes), [((0, 1),)])
        result = study._report([row], routes)
        self.assertEqual(result["exposure"]["baseline_extras"], 1)
        self.assertEqual(result["routes"]["learned"]["iou75"]["tp"], 1)
        self.assertEqual(result["fixed"]["learned"]["linked"]["iou75"], 0)
        self.assertEqual(result["fixed"]["base"]["all"]["iou50"], 1)
        self.assertEqual(result["fixed"]["direct"]["all"]["mae"], 0)
        self.assertEqual(result["comparisons"]["learned-base"]["iou50"]["references"]["reassigned"], 1)
        self.assertFalse(result["routes"]["learned"]["iou50"]["complete_pages"])

    def test_no_predictions_and_close_strict_inequality(self):
        boxes = [[1, 2, 7, 8], [1, 18, 7, 24], [1, 33, 7, 39]]
        row = record(boxes, [[512, j] for j in range(3)], width=768)
        out = sample(row, [], [])
        self.assertEqual(out["exposure"]["baseline_linked_misses"], 3)
        self.assertEqual(out["routes"]["base"]["iou50"]["fn"], 3)
        self.assertIsNone(out["fixed"]["direct"]["all"]["mean_iou"])
        self.assertEqual(out["exposure"]["no_proposal_pages"], 1)
        out = sample(row, boxes, boxes)
        self.assertEqual(out["fixed"]["median"]["portrait"]["n"], 3)
        self.assertEqual(out["fixed"]["median"]["close"]["n"], 2)
        self.assertEqual(out["fixed"]["median"]["isolated"]["n"], 1)
        self.assertEqual(out["fixed"]["median"]["interior"]["n"], 3)


class Contract(unittest.TestCase):
    def test_full_synthetic_exposure_and_independent_iou75_gate(self):
        records, routes = roster()
        routes["learned"][0][0] = [13, 1, 33, 11]
        report = study.measure(records, routes)
        self.assertEqual(report["gates"], dict(matched_iou50=True, matched_iou75=False,
                                             ordered_iou50=True, geometry_pass=False))
        self.assertEqual(report["routes"]["learned"]["iou75"]["f1"], 1409/1410)
        self.assertEqual(report["routes"]["base"]["iou50"]["ordered_pages"], 80)
        self.assertEqual(report["fixed"]["learned"]["linked"]["iou75"], 1404)
        self.assertEqual(report["exposure"]["baseline_linked_matches"], 1405)
        self.assertEqual(report["exposure"]["primary_folders"], 20)
        self.assertEqual(report["exposure"]["changed"]["learned"], dict(boxes=1, pages=1))
        self.assertEqual(report["exposure"]["fully_linked_pages"], 79)
        self.assertEqual(report["comparisons"]["learned-base"]["iou75"]["ordered_pages"]["lost"], 1)
        raw = json.dumps(report, allow_nan=False)
        self.assertFalse(any(r["image_sha256"] in raw for r in records))
        self.assertNotIn("folder_group", raw)
        self.assertNotIn('"links"', raw)

    def test_range_checks_round_absolute_coordinates_and_enforce_caps(self):
        origin = [1, 11, 41, 21]
        self.assertTrue(study._reachable(origin, [6, 8, 46, 24]))
        self.assertFalse(study._reachable(origin, [6, 7, 46, 24]))
        self.assertTrue(study._reachable([1, 2, 11, 7], [4, 2, 8, 7]))
        self.assertFalse(study._reachable([2, 2, 12, 7], [5, 2, 12, 7]))
        records, routes = roster()
        routes["median"][0][0][0] += 6
        with self.assertRaisesRegex(ValueError, "range"):
            study.measure(records, routes)
        self.assertEqual(len(study.correspondence(records, routes)), 80)

    def test_reject_incomplete_roster_wrong_links_and_page_metadata(self):
        records, routes = roster()
        with self.assertRaisesRegex(ValueError, "population"):
            study.measure(records[:-1], {k: v[:-1] for k, v in routes.items()})
        for edit in (dict(folder_group=40), dict(folder_group=61), dict(folder_group=True), dict(label=""),
                     dict(image_sha256=records[1]["image_sha256"]), dict(image_sha256="bad"),
                     dict(links=[]), dict(width=False)):
            self.assertRaises(ValueError, study.correspondence, [dict(records[0], **edit), *records[1:]], routes)
        for link in ([512, 1], [512, True], [0, 10], [512, -2], ["512", 0], [1]):
            records[0]["links"][0] = link
            self.assertRaises(ValueError, study.correspondence, records, routes)
        records[0]["links"][0] = None
        self.assertRaisesRegex(ValueError, "population", study.measure, records, routes)

    def test_route_integrity(self):
        box = [0, 0, 10, 10]
        rows = [record([box], [None])]
        routes = {name: [[box]] for name in study.METHODS}
        for edit in (dict(extra=[]), dict(base=[]), dict(median=[[]]), dict(learned=[None]),
                     dict(direct=[[[0, 0, 8, 8]]]), dict(median=[[[0, 0, 3, 2.5]]]),
                     dict(learned=[[[0, 0, 10, 769]]]), dict(base=[[[0, False, 10, 10]]])):
            with self.assertRaises(ValueError):
                study.correspondence(rows, dict(routes, **edit))


if __name__ == "__main__":
    unittest.main()
