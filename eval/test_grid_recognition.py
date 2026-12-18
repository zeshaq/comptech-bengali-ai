"""Tiny invented geometry, scripted text and local content parser only."""
from copy import deepcopy
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import grid_recognition as grid
from test_reader_line_content import fixture, stage

REPO = Path.home() / "comptech-document-reader"


def rect(x, y, u, v):
    return [[x, y], [u, y], [u, v], [x, v]]


def synthetic():
    page = dict(table=True, kind="toy", cells=[], lines=[])
    route = dict(structural=True, inverse=[[1, 0, 0], [0, 1, 0]], crops=[])
    predictions = []
    for r, c, width, n in ((0, 0, 1, 2), (0, 1, 1, 1), (0, 2, 1, 0), (1, 0, 3, 1)):
        x, y = 100*c, 80*r
        key = [r, c]
        span = [1, width]
        page["cells"].append(dict(cell=key, span=span, count=n, quad=rect(x, y, x+100*width, y+80)))
        for part in range(n):
            top = y+40*part
            w = [rect(x+2, top+4, x+15, top+18), rect(x+24, top+5, x+48, top+16)]
            q = rect(x+2, top+4, x+48, top+18)
            page["lines"].append(dict(ref="দশ ০৯", quad=q, words=w, cell=key, part=part))
            route["crops"].append(dict(box_r=[x, top, x+64, top+24], actual=rect(x, top, x+64, top+24),
                                       cell=key, part=part, span=span, version=f"case-{len(predictions)}"))
            predictions.append(dict(crop=len(predictions), text="দশ ০৯", quad=q,
                                    words=[dict(text="দশ", quad=w[0]), dict(text="০৯", quad=w[1])]))
    return page, route, predictions


class Geometry(unittest.TestCase):
    def test_assignment(self):
        rng = Random(17)
        for _ in range(120):
            n = rng.randrange(7)
            matrix = [[rng.choice([0, .25, .5, .75, 1]) for _ in range(n)] for _ in range(rng.randrange(8))]
            self.assertEqual(grid.match(matrix), grid.spotting.match(matrix))
        self.assertEqual(grid.match([[1, .5], [.5, .49]]), ((0, 1), (1, 0)))
        self.assertEqual(len(grid.match([[int(i == j) for i in range(70)] for j in range(70)])), 70)

    def test_projection(self):
        route = dict(inverse=[[0, -1, 95], [1, 0, 2]])
        crop = dict(box_r=[5, 12, 15, 22])
        self.assertEqual(grid.project(route, crop, [1, 2, 3, 9]), [[81, 8], [81, 10], [74, 10], [74, 8]])

    def test_complete_and_missing(self):
        page, route, output = synthetic()
        counts, hits = grid.quality(page, route, output)
        self.assertEqual(counts["joint"]["structural_complete"], 1)
        self.assertEqual((len(hits["cells"]), len(hits["rows"]), len(hits["words"])), (3, 2, 8))
        self.assertEqual(counts["digits"]["leading_exact"], 4)
        empty, _ = grid.quality(page, route, [])
        self.assertEqual((empty["words"]["missed"], empty["lines"]["missed"]), (8, 4))
        self.assertEqual((empty["digits"]["digit_words"], empty["digits"]["digit_exact"]), (4, 0))
        self.assertEqual(empty["joint"]["cells_exact"], 0)

    def test_wrong_span_part_or_clipping(self):
        page, route, output = synthetic()
        for index, update in ((0, dict(part=1)), (3, dict(span=[1, 1])),
                              (1, dict(actual=rect(0, 40, 43, 64))), (0, dict(actual=rect(-1, 0, 60, 24)))):
            changed = deepcopy(route)
            changed["crops"][index].update(update)
            counts, _ = grid.quality(page, changed, output)
            self.assertEqual(counts["joint"]["owned_exact"], 3)
            self.assertEqual(counts["joint"]["cells_exact"], 2)
            self.assertEqual(counts["joint"]["ordered_complete"], 1)
            self.assertEqual(counts["joint"]["structural_complete"], 0)

    def test_order_without_text_matching(self):
        page, route, output = synthetic()
        route["crops"].reverse()
        output = [dict(line, crop=i) for i, line in enumerate(reversed(output))]
        counts, _ = grid.quality(page, route, output)
        self.assertEqual(counts["lines"]["inversions"], 6)
        self.assertEqual(counts["joint"]["ordered_complete"], 0)
        self.assertEqual(counts["joint"]["cells_exact"], 2)
        self.assertEqual(counts["joint"]["rows_exact"], 1)
        self.assertEqual(counts["joint"]["owned_exact"], 4)

    def test_merged_line_keeps_words(self):
        page, route, output = synthetic()
        one = [dict(crop=0, quad=rect(2, 4, 148, 18), text="দশ ০৯ দশ ০৯",
                    words=output[0]["words"] + output[2]["words"])]
        counts, _ = grid.quality(page, route, one)
        self.assertEqual((counts["lines"]["exact"], counts["words"]["exact"]), (0, 4))
        self.assertEqual(counts["lines"]["extra"], 1)
        self.assertEqual(counts["joint"]["cells_exact"], 0)

    def test_repeated_label_duplicates_and_empty_tag(self):
        page, route, output = synthetic()
        route["crops"].append(dict(route["crops"][2], cell=[0, 2]))
        output.append(dict(output[2], crop=4))
        output[2]["words"][0] = dict(text="উলট", quad=output[2]["words"][0]["quad"])
        output[2]["text"] = "উলট ০৯"
        output[-1]["words"] = output[0]["words"]  # two extra words at a different repeated location
        counts, _ = grid.quality(page, route, output)
        self.assertEqual(counts["lines"]["duplicate"], 1)
        self.assertEqual(counts["lines"]["exact"], 3)
        self.assertEqual(counts["words"]["duplicate"], 2)
        self.assertEqual(counts["digits"]["extra_digit_words"], 1)
        self.assertEqual(counts["joint"]["empty_tagged"], 1)
        self.assertEqual(counts["joint"]["rows_exact"], 1)
        self.assertEqual(counts["joint"]["structural_complete"], 0)

    def test_word_wrong_line_split_and_digits(self):
        page, route, output = synthetic()
        output[0]["words"][1]["text"] = "09"
        output[0]["text"] = "দশ 09"
        output[1]["words"][1]["text"] = "৯"
        output[1]["text"] = "দশ ৯"
        output[2]["words"], output[3]["words"] = output[3]["words"], output[2]["words"]
        counts, _ = grid.quality(page, route, output)
        self.assertEqual(counts["digits"]["digit_script_only"], 1)
        self.assertEqual(counts["digits"]["dropped_zero"], 1)
        self.assertEqual(counts["words"]["exact"], 6)
        self.assertEqual(counts["lines"]["exact"], 2)
        self.assertEqual(counts["joint"]["lines_exact_with_words"], 0)


@unittest.skipUnless((REPO / ".git").exists(), "needs local Reader archive")
class Content(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = cls.enterClassContext(grid.reader.pinned(REPO))

    def test_one_rejection_withholds_page_and_preserves_misses(self):
        page, route, _ = synthetic()
        good = fixture()[0]
        bad = fixture(22)[0]
        for item, obs, scores in (good, bad):
            obs["words"][0]["text"] = "দশ"
            obs["words"][1]["text"] = "০৯"
        bad[1]["words"][0]["text"] = ""
        for crop in route["crops"]:
            crop["id"] = good[0]["id"]
        v5 = deepcopy(route)
        v5["crops"][0]["id"] = bad[0]["id"]
        record = dict(active=True, page=page, routes=dict(v5=v5, trial=route))
        base = grid.compare(self.engine, [record], {t[0]["id"]: t for t in (good, bad)})["tables"]
        self.assertEqual(base["v5"]["rejections"]["empty_word"], 1)
        self.assertEqual(base["v5"]["raw_words"]["exact"], 7)
        self.assertEqual(base["v5"]["content_words"]["missed"], 8)
        self.assertEqual(base["trial"]["content_joint"]["structural_complete"], 1)
        self.assertEqual(base["paired"]["content_words"]["gained"], 8)
        self.assertEqual(base["paired"]["raw_words"]["gained"], 1)
        self.assertEqual(base["paired"]["raw_words"]["both"], 7)

    def test_unread_crop_and_zero_call_blank(self):
        page, route, _ = synthetic()
        blank = fixture(blank=True)[0]
        route["crops"] = [dict(route["crops"][0], id=blank[0]["id"])]
        lines, rejected = grid.readings(self.engine, route, {blank[0]["id"]: blank})
        self.assertEqual((lines, rejected["no_regions"]), ([], 1))
        page.update(table=False, kind="empty", lines=[], cells=[])
        route.update(crops=[], structural=False)
        data = [dict(active=False, page=page, routes=dict(v5=route, trial=route))]
        report = grid.compare(self.engine, data, {})["controls"]["trial"]
        self.assertEqual(report["activity"]["blank_zero_calls"], 1)
        self.assertEqual(report["activity"]["all_accepted_pages"], 0)
        self.assertEqual(report["content_joint"]["ordered_complete"], 0)


class Integrity(unittest.TestCase):
    def test_calibration_receipt_and_recomputed_scores(self):
        with TemporaryDirectory() as temp:
            tmp = Path(temp)
            inputs, obs, scores, expected = stage(tmp, [fixture()])
            source = grid.reader.validated(inputs, obs, scores, expected)[0]
            proof = dict(observations=grid.digest(obs.read_bytes()), summary="synthetic")
            receipt = grid.confidence.write_scores(tmp / "calculated", proof, grid.MODEL, [source[2]])
            path = tmp / "calculated/scored.jsonl"
            self.assertEqual(path.read_bytes(), grid.confidence.pack(source[2]))
            args = inputs, obs, path, tmp / "unused", expected
            with patch.object(grid.confidence, "load_model", return_value=dict(heads={})), \
                    patch.object(grid.confidence, "load_run", return_value=(proof, [])), \
                    patch.object(grid.confidence.lc, "apply", return_value=source[2]):
                self.assertEqual(len(grid.validate(*args)[1]), 1)
                path.write_bytes(grid.confidence.pack(dict(source[2], line_score=.8)))
                with self.assertRaisesRegex(ValueError, "scores changed"):
                    grid.validate(*args)
                path.write_bytes(grid.confidence.pack(source[2]))
                (path.parent / "receipt.json").write_bytes(grid.confidence.pack(dict(receipt, n=2)))
                with self.assertRaisesRegex(ValueError, "receipt"):
                    grid.validate(*args)
