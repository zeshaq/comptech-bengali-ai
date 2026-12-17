"""Invented monochrome marks only. No models, font dependency or saved examples."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import unittest

import numpy as np
from PIL import Image, ImageDraw

from ink import Line
from robust_ink import RobustLine, measured


def sample(style="", *, paper=174, depth=35, noise=3, text=True, gap=29, inset=13):
    """Two block letters with intentionally nonuniform illumination and support."""
    width, height = 173, 83
    image = Image.new("L", (width, height), paper)
    brush = ImageDraw.Draw(image)
    if style == "frame":
        brush.rectangle((inset, inset, width - inset - 1, height - inset - 1), outline=paper - 84, width=3)
    if style == "rule":
        brush.line((2, 10, width - 7, 17), fill=paper - 78, width=2)
    if style == "dust":
        for x in range(8, width - 5, 24):
            brush.ellipse((x, 9, x + 4, 13), fill=paper - 90)
    pixels = np.array(image, dtype=np.int16)
    if style == "slope":
        pixels -= np.arange(width) // 4 + np.arange(height)[:, None] // 3
    if style == "fold":
        pixels -= np.maximum(0, 31 - 2 * abs(np.arange(width) - 52))
    boxes = []
    if text:
        for x in (40, 59 + gap):
            pixels[29:53, x:x+4] -= depth
            pixels[29:53, x+15:x+19] -= depth
            pixels[37:41, x+4:x+15] -= depth
            boxes.append([x, 29, x+19, 53])
    rng = np.random.default_rng(224)
    pixels += rng.integers(-noise, noise + 1, pixels.shape, dtype=np.int16)
    return np.clip(pixels, 0, 255).astype(np.uint8), boxes


class RobustInk(unittest.TestCase):
    def test_nonuniform_paper_and_borders(self):
        for style in ("rule", "frame", "dust", "slope", "fold"):
            for inset in (3, 15, 23):
                for text in (False, True):
                    with self.subTest(style=style, inset=inset, text=text):
                        pixels, boxes = sample(style, text=text, inset=inset)
                        pixels.flags.writeable = False
                        line = RobustLine.observe(pixels)
                        self.assertIs(line.pixels, pixels)
                        self.assertEqual(line.regions([True] * len(line.gaps)), boxes)
                        self.assertEqual(line.gaps, [(59, 88)] if text else [])

    def test_brightness_and_ink_are_independent(self):
        for level, depth in ((43, 14), (98, 77), (129, 23), (204, 99), (255, 211)):
            pixels, boxes = sample(paper=level, depth=depth, noise=0)
            line = RobustLine.observe(pixels)
            self.assertEqual(line.regions([True]), boxes)
            self.assertEqual(line.regions([False]), [[40, 29, 107, 53]])
            self.assertEqual(line.ink.dtype, bool)
            self.assertTrue(np.all(pixels[line.ink] == level-depth))

    def test_exact_clean_control_and_native_gap_contexts(self):
        self.assertIs(RobustLine.contexts, Line.contexts)
        self.assertIs(RobustLine.regions, Line.regions)
        for gap in (1, 2, 8, 31):
            pixels, boxes = sample(paper=212, depth=161, noise=0, gap=gap)
            base, new = Line.observe(pixels), RobustLine.observe(pixels)
            self.assertTrue(np.array_equal(base.ink, new.ink))
            self.assertEqual(new.regions([True]), boxes)
            self.assertEqual(new.extent, base.extent)
            (view, ratio), = new.contexts()
            self.assertEqual(ratio, gap/24)
            self.assertTrue(np.array_equal(view, next(base.contexts())[0]))
            for box in boxes:
                tensor, length = new.word(box)
                original, n = base.word(box)
                self.assertTrue(np.array_equal(tensor, original))
                self.assertEqual(length, n)

    def test_preserve_nearby_detached_dot(self):
        pixels, boxes = sample(noise=0)
        pixels[24:27, 40:43] = pixels.min()
        boxes[0][1] = 24
        self.assertEqual(RobustLine.observe(pixels).regions([True]), boxes)

    def test_normalized_word_suppresses_gradient(self):
        marked, boxes = sample("slope", noise=0)
        plain, _ = sample(noise=0)
        new = RobustLine.observe(marked)
        self.assertEqual(new.regions([True]), boxes)
        for box in boxes:
            reference, n = Line.observe(plain).word(box)
            base, _ = Line.observe(marked).word(box)
            tensor, length = new.word(box)
            self.assertEqual(n, length)
            self.assertEqual(tensor.dtype, np.uint8)
            self.assertLess(np.abs(tensor.astype(float)-reference).sum(), np.abs(base.astype(float)-reference).sum())

    def test_unseen_blank_shapes_and_sensor_noise(self):
        rng = np.random.default_rng(311)
        for shape in ((4, 4), (13, 91), (73, 1187), (163, 65), (256, 2048)):
            for mode in ("salt", "normal", "gradient"):
                plane = np.full(shape, 136, dtype=np.int16)
                if mode == "salt":
                    plane[rng.random(shape) < .01] = 7
                elif mode == "normal":
                    plane += np.rint(rng.normal(0, 7, shape)).astype(np.int16)
                else:
                    plane += np.arange(shape[0])[:, None] // 3
                line = RobustLine.observe(plane.astype(np.uint8))
                self.assertEqual((line.extent, line.gaps, line.regions([])), ((), [], []))

    def test_wrong_input(self):
        for pixels in (np.zeros((11, 17)), np.zeros((3, 4), np.uint8), np.zeros((24, 24, 3), np.uint8)):
            with self.assertRaises(ValueError):
                RobustLine.observe(pixels)


def observation(text=True):
    pixels, boxes = sample("frame", text=text)
    blob = BytesIO()
    Image.fromarray(pixels).save(blob, format="PNG")
    raw = blob.getvalue()
    key = sha256(raw).hexdigest()
    item = dict(id=key, img=key + ".png", image_sha256=key, width=173, height=83)
    words = [dict(box=b, score=.76, text="") for b in boxes]
    row = dict(item, extent=[40, 29, 107, 53] if text else [], gaps=[[59, 88, 0.]] if text else [],
               contrast=int(pixels.max()) - int(pixels.min()), words=words)
    return raw, item, row


class Remeasure(unittest.TestCase):
    def test_ordered_regions_including_empty_text_and_rejected_cut(self):
        measured(*observation(False))
        raw, item, row = observation()
        measured(raw, item, row)
        row["gaps"][0][2] = -.1
        row["words"] = [dict(row["words"][0], box=row["extent"])]
        measured(raw, item, row)

    def test_detect_mutations(self):
        raw, item, row = observation()
        for key, value in (("width", 173.), ("contrast", 0), ("extra", True), ("gaps", []),
                           ("gaps", [[59, 88, float("inf")]]), ("gaps", [[59, 88, -.5]]),
                           ("gaps", [[60, 88, .1]]), ("extent", [40, 29, 107., 53]), ("words", [])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                measured(raw, item, dict(row, **{key: value}))
        for key, value in (("score", True), ("box", [40, 29, 60, 53]), ("text", 0)):
            changed = deepcopy(row)
            changed["words"][0][key] = value
            with self.assertRaises(ValueError):
                measured(raw, item, changed)
        with self.assertRaises(ValueError):
            measured(raw[:-1], item, row)
