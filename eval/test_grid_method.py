"""Tiny, invented CPU development cases for the closed-chamber grid method."""
from copy import deepcopy
import math
from pathlib import Path
import unittest

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import grid_method as method


ROOT = Path(__file__).resolve().parents[1]
FONT = ROOT / "eval/fonts/NotoSerifBengali-Regular.ttf"
XS, YS = (32, 192, 378, 600), (76, 191, 276, 380)
SLOTS = (
    (0, 0, 1, 2, ("দাম ০৩", "ছাতা ৩৪")),
    (0, 2, 2, 1, ("ছাতা ৩৪",)),
    (1, 0, 1, 1, ()),
    (1, 1, 1, 1, ("বই ১৫",)),
    (2, 0, 1, 1, ("১২৩",)),
    (2, 1, 1, 1, ("বই ১৫",)),
    (2, 2, 1, 1, ("পাত্র ২৮",)),
)


def corners(box):
    l, t, r, b = box
    return np.array([(l, t), (r, t), (r, b), (l, b)], float)


def contains(outer, inner, tol=1.e-6):
    poly = np.array(outer, np.float32)
    return all(cv2.pointPolygonTest(poly, (float(x), float(y)), True) >= -tol for x, y in inner)


def page(angle=0, thickness=2, shade=72, surround=True, defect=None):
    """Construct a fresh page. Ink rectangles and the forward rotation stay in the test."""
    base = Image.new("L", (647, 451), 251)
    draw = ImageDraw.Draw(base)
    font = ImageFont.truetype(FONT, 25, layout_engine=ImageFont.Layout.RAQM)
    refs, cells = [], []

    def write(text, x, y, **tag):
        layer = Image.new("L", base.size)
        ImageDraw.Draw(layer).text((x, y), text, font=font, fill=255, anchor="lt")
        refs.append(dict(tag, quad=corners(layer.getbbox())))
        base.paste(20, (0, 0), layer)

    if surround:
        write("খাতা দেখে লিখুন", 120, 18)
    for r, c, dr, dc, words in SLOTS:
        l, t, u, v = XS[c], YS[r], XS[c+dc], YS[r+dr]
        rect = (l, t, u, v)
        cells.append(dict(cell=[r, c], span=[dr, dc], count=len(words), quad=corners(rect)))
        if defect not in ("plain", "ruled"):
            draw.line([(l, t), (u, t), (u, v), (l, v), (l, t)], fill=shade, width=thickness)
        if defect != "empty":
            for part, line in enumerate(words):
                write(line, l+26, t+15+part*45, cell=[r, c], span=[dr, dc], part=part)
    if surround:
        write("দুই পাতা", 196, 407)
    if defect == "broken":
        draw.rectangle((XS[0]-8, 122, XS[0]+8, 149), fill=251)
    if defect == "partial":
        draw.rectangle((XS[1]-8, 228, XS[1]+8, 242), fill=251)
    if defect == "detached":
        for x in XS:
            for y in YS:
                draw.rectangle((x-6, y-6, x+6, y+6), fill=251)
    if defect == "side":
        write("১", 6, 115)
    if defect == "faint_side":
        # Source ink below the line contrast threshold must still be accounted for.
        draw.rectangle((8, 127, 13, 137), fill=234)
    if defect == "attached":
        draw.rectangle((XS[0], 92, XS[0]+30, 98), fill=24)
    if defect == "near":
        draw.rectangle((XS[0]+3, 120, XS[0]+15, 130), fill=24)
    if defect == "ruled":
        for y in YS:
            draw.line([(8, y), (634, y)], fill=shade, width=thickness)

    img = base.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=251)
    theta = math.radians(angle)
    rotation = np.array([[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]])
    for entry in refs + cells:
        entry["quad"] = ((entry["quad"] - np.array(base.size)/2) @ rotation.T + np.array(img.size)/2)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_GRAY2BGR), refs, cells


class GridMethod(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def check_layout(self, angle, thickness, shade, surround):
        image, refs, cells = page(angle, thickness, shade, surround)
        original = image.copy()
        baseline = {"angle": 0, "lines": []}
        result = method.choose(image, baseline)
        self.assertIsNot(result, baseline)
        self.assertEqual(result, method.choose(image, baseline))
        self.assertTrue(result["offline_grid_method"])
        self.assertLess(abs(result["angle"] + angle), 0.06)
        self.assertNotIn("rules_mask", result)
        self.assertTrue(np.array_equal(image, original))
        self.assertEqual(len(result["cells"]), len(cells))
        for pred, ref in zip(result["cells"], cells, strict=True):
            for key in ("span", "cell", "count"):
                self.assertEqual(pred[key], ref[key])
            self.assertLess(np.max(np.abs(pred["quad"] - ref["quad"])), 2.0)

        canvas = method.segment_v5.deskew_full(image, result["angle"])
        crops = method.segment_v5.crops_v5(image, result)
        self.assertEqual(len(crops), len(refs))
        # Independent pixel-edge transform. Compare the expanded canvas centers,
        # accounting for v5 rotation about (width/2, height/2) in center coordinates.
        theta = math.radians(result["angle"])
        rot = np.array([[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]])
        origin = (np.array(image.shape[1::-1]) + 1) / 2
        dest = (np.array(canvas.shape[1::-1]) + 1) / 2
        for row, crop, ref in zip(result["lines"], crops, refs, strict=True):
            x, y, u, v = row["box_r"]
            self.assertTrue(np.array_equal(crop, canvas[y:v, x:u]))
            if angle == 0:
                self.assertTrue(np.array_equal(crop, original[y:v, x:u]))
            expected = (corners(row["box_r"]) - dest) @ rot + origin
            np.testing.assert_allclose(row["poly"], expected, atol=1e-9, rtol=0)
            via_inverse = corners(row["box_r"]) @ np.array(result["inverse"])[:, :2].T
            via_inverse += np.array(result["inverse"])[:, 2]
            np.testing.assert_allclose(via_inverse, expected, atol=1.e-9, rtol=0)
            for key in ("cell", "span", "part"):
                self.assertEqual(key in row, key in ref)
                self.assertEqual(row.get(key), ref.get(key))
            self.assertTrue(contains(row["poly"], ref["quad"]))
            if "cell" in row:
                cell = next(c for c in cells if c["cell"] == ref["cell"])
                self.assertTrue(contains(cell["quad"], row["poly"]))
            area = cv2.contourArea(np.array(ref["quad"], np.float32))
            self.assertGreaterEqual(area / ((u-x)*(v-y)), 0.5)

    def test_structured(self):
        for a, t, shade, surround in ((0, 1, 65, False), (0, 3, 205, True), (1.8, 2, 83, True),
                                      (-4.6, 1, 32, False), (5.3, 4, 186, True), (-1.6, 1, 218, True)):
            with self.subTest(angle=a, weight=t):
                self.check_layout(a, t, shade, surround)

    def test_controls(self):
        baseline = dict(lines=[dict(box_r=[3, 4, 72, 30])], angle=0.75, dbg=dict(table=False))
        for defect in ("empty", "broken", "partial", "detached", "side", "faint_side",
                       "attached", "near", "ruled", "plain"):
            for angle in (0, -2.1):
                with self.subTest(defect=defect, angle=angle):
                    image, _, _ = page(angle, defect=defect)
                    frozen = deepcopy(baseline)
                    pixels = method.segment_v5.crops_v5(image, baseline)
                    candidate = method.choose(image, baseline)
                    self.assertIs(candidate, baseline)
                    self.assertEqual(frozen, baseline)
                    self.assertTrue(np.array_equal(pixels[0], method.segment_v5.crops_v5(image, candidate)[0]))

    def test_four_independent_occurrences(self):
        image = np.full((230, 440, 3), 255, np.uint8)
        for x in (22, 173, 419):
            cv2.line(image, (x, 14), (x, 206), (90,)*3)
        for y in (14, 99, 206):
            cv2.line(image, (22, y), (419, y), (90,)*3)
        for y in (64, 151):
            for x in (51, 267):
                cv2.putText(image, "003", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,)*3, 2)
        result = method.propose(image)
        self.assertEqual([line["cell"] for line in result["lines"]], [[0, 0], [0, 1], [1, 0], [1, 1]])
        self.assertEqual(len({tuple(line["box_r"]) for line in result["lines"]}), 4)
        self.assertEqual(len({crop.tobytes() for crop in method.segment_v5.crops_v5(image, result)}), 1)
        self.assertEqual(len(result["cells"]), 4)

    def test_scope_limits(self):
        base = dict(lines=[])
        image = page()[0]
        pair = np.concatenate((image, image), axis=1)
        for sample in (page(8)[0], image // 2, image[:, :, 0], image.astype(float), pair):
            self.assertIs(method.choose(sample, base), base)

    def test_preexisting_result(self):
        image, _, _ = page()
        for baseline in (dict(lines=[], dbg=dict(table=True)), dict(lines=[dict(cell=[0, 0])]),
                         dict(lines=[], rules_mask=np.ones((3, 4), np.uint8))):
            self.assertIs(method.choose(image, baseline), baseline)

    def test_v5_round_trip(self):
        for image, activate in ((page(2.9)[0], True), (page(defect="partial")[0], False),
                                (np.full((180, 320, 3), 255, np.uint8), False)):
            baseline = method.segment_v5.segment_lines_v5(image)
            geometry = deepcopy((baseline["angle"], baseline["lines"]))
            original = method.segment_v5.crops_v5(image, baseline)
            result = method.choose(image, baseline)
            self.assertEqual(geometry, (baseline["angle"], baseline["lines"]))
            self.assertEqual(result is not baseline, activate)
            if not activate:
                for old, new in zip(original, method.segment_v5.crops_v5(image, result), strict=True):
                    self.assertTrue(np.array_equal(old, new))


if __name__ == "__main__":
    unittest.main()
