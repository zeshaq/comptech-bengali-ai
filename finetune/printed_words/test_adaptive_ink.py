"""Synthetic CPU checks of the adaptive boundary ablations. No model or corpus files."""
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HAS_PIXELS = all(find_spec(name) for name in ("numpy", "PIL"))
if HAS_PIXELS:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import adaptive_ink as adaptive
    from adaptive_ink import AdaptiveLine as Sample
    from ink import digest, Line
    import observe_adaptive as runner


def blocks(dark=30, size=3):
    pixels = np.full((36, 96), 242, np.uint8)
    pixels[8:28, 9:37] = dark
    pixels[8:28, 37+size:65+size] = dark
    return pixels


def png(pixels):
    buf = BytesIO()
    Image.fromarray(pixels).save(buf, format="PNG")
    raw = buf.getvalue()
    key = sha256(raw).hexdigest()
    item = dict(id=key, img=key + ".png", image_sha256=key, width=pixels.shape[1], height=pixels.shape[0])
    return item, raw


def observation(line):
    # Deliberately empty transcripts and a zero logit exercise inclusive cut semantics.
    return dict(contrast=int(line.pixels.max()) - int(line.pixels.min()), extent=list(line.extent),
                gaps=[[a, b, 0.0] for a, b in line.gaps],
                words=[dict(text="", score=0.0, box=b) for b in line.regions([True]*len(line.gaps))])


@unittest.skipUnless(HAS_PIXELS, "Needs NumPy and Pillow")
class Boundaries(unittest.TestCase):
    def test_modes_are_orthogonal(self):
        faint = blocks(210)
        self.assertFalse(Line.observe(faint).extent)
        for mode in adaptive.MODES:
            sample = Sample.observe(faint, mode)
            self.assertIs(sample.pixels, faint)
            if mode in ("original", "gap"):
                self.assertEqual(sample.extent, ())
                continue
            self.assertEqual(sample.extent, (9, 8, 68, 28))
            self.assertEqual(sample.gaps, [(37, 40)])
            (view, ratio), = sample.contexts()
            self.assertEqual(view.shape, (32, 64))
            self.assertEqual(ratio, (3 if mode == "mask" else 7)/20)
            self.assertEqual(sample.regions([True]), [[9, 8, 37, 28], [40, 8, 68, 28]])
            self.assertEqual(sample.regions([False]), [[9, 8, 68, 28]])
        with self.assertRaises(ValueError):
            Sample.observe(faint, "unknown")

    def test_spacing_only_changes_cut_view(self):
        pixels = blocks()
        baseline = Line.observe(pixels)
        adapted = Sample.observe(pixels, "gap")
        np.testing.assert_array_equal(baseline.ink, adapted.ink)
        self.assertEqual(baseline.gaps, adapted.gaps)
        self.assertEqual(adapted.gaps, [(37, 40)])
        (v1, _), = baseline.contexts()
        (v2, _), = adapted.contexts()
        self.assertGreater((v2.max(axis=0) == 0).sum(), (v1.max(axis=0) == 0).sum())
        for cut in (True, False):
            boxes = adapted.regions([cut])
            self.assertEqual(boxes, baseline.regions([cut]))
            for box in boxes:
                x, n = adapted.word(box)
                y, m = baseline.word(box)
                self.assertEqual(n, m)
                np.testing.assert_array_equal(x, y)

    def test_ordinary_spacing_and_regular_glyphs(self):
        ordinary = blocks(size=10)
        regular = np.full((36, 268), 227, np.uint8)
        regular[8:28, 5:265] = 28
        for x in range(14, 260, 13):
            regular[8:28, x:x+4] = 227
        for pixels in (ordinary, regular):
            base, line = Line.observe(pixels), Sample.observe(pixels)
            self.assertEqual(adaptive.view_widths(line), [b-a for a, b in base.gaps])
            for (v, r), (u, t) in zip(base.contexts(), line.contexts(), strict=True):
                self.assertEqual(r, t)
                np.testing.assert_array_equal(v, u)
        joined = Sample.observe(blocks(size=0))
        self.assertEqual(joined.gaps, [])
        self.assertEqual(joined.regions([]), [[9, 8, 65, 28]])

    def test_narrow_stem_with_short_shoulder(self):
        pixels = np.full((38, 28), 240, np.uint8)
        pixels[8:26, 14:16] = 60
        pixels[9:12, 10:14] = 60
        sample = Sample.observe(pixels)
        self.assertEqual(sample.extent, (10, 8, 16, 26))
        np.testing.assert_array_equal(sample.ink, Line.observe(pixels).ink)

    def test_flat_textured_and_ruled_blanks(self):
        rng = np.random.default_rng(45)
        x = np.arange(180)
        ramp = np.tile(np.linspace(204, 245, len(x)), (44, 1))
        blanks = [np.full_like(ramp, 212), ramp, ramp + rng.normal(0, 4, ramp.shape),
                  ramp - 25*np.exp(-((x-49)/4)**2)]
        dust = ramp.copy()
        dust[::4, ::6] -= 135
        blanks.append(dust)
        for tone in (30, 175, 220):
            for width in (1, 2, 3):
                fixture = Image.new("L", (180, 44), 240)
                pen = ImageDraw.Draw(fixture)
                pen.rectangle((3, 3, 176, 40), outline=tone, width=width)
                blanks.append(np.asarray(fixture))
                rule = ramp.copy()
                rule[36:36+width, 2:178] = tone
                blanks.append(rule)
        for i, image in enumerate(blanks):
            with self.subTest(i=i):
                line = Sample.observe(image.astype(np.uint8))
                self.assertFalse(line.extent)
                self.assertEqual(line.regions([]), [])

    def test_faint_ink_under_uneven_paper(self):
        rng = np.random.default_rng(67)
        ink = blocks() < 100
        pixels = np.linspace(215, 244, ink.shape[1]) + rng.normal(0, 2, ink.shape) - 38*ink
        pixels = pixels.astype(np.uint8)
        pixels[5, 4] = 198
        self.assertFalse(Line.observe(pixels).extent)
        sample = Sample.observe(pixels)
        np.testing.assert_array_equal(sample.ink, ink)

    def test_bengali_antialiasing(self):
        font = Path(__file__).resolve().parents[2] / "eval/fonts/NotoSansBengali-Regular.ttf"
        if not font.is_file():
            self.skipTest("Run with the repository font")
        image = Image.new("L", (256, 64), 239)
        pen = ImageDraw.Draw(image)
        face = ImageFont.truetype(str(font), 34)
        for x, text in ((10, "জবা"), (130, "পালকি")):
            pen.text((x, 45), text, fill=199, anchor="ls", font=face)
        line = Sample.observe(np.asarray(image))
        cuts = [a < 115 < b for a, b in line.gaps]
        self.assertEqual(sum(cuts), 1)
        first, second = line.regions(cuts)
        self.assertLess(first[2], 115)
        self.assertGreater(second[0], 115)
        for x, y, u, v in (first, second):
            self.assertTrue(line.ink[y:v, x:u].any(axis=0)[[0, -1]].all())
            self.assertTrue(line.ink[y:v, x:u].any(axis=1)[[0, -1]].all())


@unittest.skipUnless(HAS_PIXELS, "Needs NumPy and Pillow")
class Records(unittest.TestCase):
    def test_recompute_and_reject_corruption(self):
        item, raw = png(blocks(210))
        record = dict(item, **observation(Sample.observe(blocks(210))))
        adaptive.measured(raw, item, record)
        with self.assertRaises(ValueError):
            adaptive.measured(raw, item, record, "original")
        with self.assertRaises(ValueError):
            adaptive.measured(raw+b"x", item, record)
        for edit in (
            lambda r: r.update(width=99),
            lambda r: r.update(contrast=True),
            lambda r: r.update(extra=1),
            lambda r: r["extent"].__setitem__(0, 10),
            lambda r: r["gaps"][0].__setitem__(0, 38),
            lambda r: r["gaps"][0].__setitem__(2, float("nan")),
            lambda r: r["gaps"][0].__setitem__(2, -.1),
            lambda r: r["words"].pop(),
            lambda r: r["words"][0].update(box=[9, 8, 37, 27]),
            lambda r: r["words"][0].update(score=True),
        ):
            invalid = deepcopy(record)
            edit(invalid)
            with self.assertRaises(ValueError):
                adaptive.measured(raw, item, invalid)

    def test_replay_partial_batch_and_blind_manifest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "inputs"
            folder.mkdir()
            items = []
            for i in range(33):
                item, raw = png(blocks(180+i))
                items.append(item)
                (folder / item["img"]).write_bytes(raw)
            path = folder / "manifest.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in items))
            args = SimpleNamespace(model_sha256=runner.MODEL, tag=runner.TAG, input=folder,
                                   input_sha256=digest(path), out=root / "out", batch=32, mode="both")
            self.assertEqual(runner.validate(args), items)
            for k, bad in (("model_sha256", "e"*64), ("tag", "other"), ("mode", "bad"), ("batch", 1),
                           ("input_sha256", "e"*64), ("out", folder)):
                with patch.object(args, k, bad), self.assertRaises(ValueError):
                    runner.validate(args)
            for mode in adaptive.MODES:
                batches = []

                def fake(lines):
                    batches.append(len(lines))
                    return [observation(line) for line in lines]

                rows, times = runner.collect(folder, items, mode, fake, lambda: None)
                self.assertEqual(batches, [32, 1])
                self.assertEqual(len(times), 2)
                for item, row in zip(items, rows, strict=True):
                    adaptive.measured((folder/item["img"]).read_bytes(), item, row, mode)
            items[0]["label"] = "hidden"
            path.write_text("".join(json.dumps(row) + "\n" for row in items))
            args.input_sha256 = digest(path)
            with self.assertRaises(ValueError):
                runner.validate(args)

    def test_pins(self):
        root = Path(__file__).parent
        stub = SimpleNamespace(__file__=root / "observe_confidence.py", scripts=lambda: {})
        self.assertEqual(runner.scripts(stub)["adaptive_ink.py"], digest(root / "adaptive_ink.py"))
        with patch.object(runner, "ADAPTIVE", "f"*64), self.assertRaises(ValueError):
            runner.scripts(stub)

    @unittest.skipUnless(all(find_spec(n) for n in ("torch", "safetensors")), "Needs lab Torch")
    def test_original_hook_on_cpu(self):
        import observe_confidence as collector
        torch = collector.torch

        class Gaps(torch.nn.Module):
            def forward(self, masks, widths):
                return widths - .25

        model = SimpleNamespace(training=False, cuts=Gaps(), alphabet="৭",
                                reader=lambda pixels: torch.zeros(len(pixels), 64, 2))
        self.assertEqual(len(runner.scripts(collector)), 6)
        for mode, count in zip(adaptive.MODES, (0, 1, 0, 2), strict=True):
            line = Sample.observe(blocks(210), mode)
            record, = collector.observe(model, [line], "cpu")
            self.assertEqual(len(record["words"]), count)
            self.assertFalse(model.cuts._forward_hooks)
            item, raw = png(line.pixels)
            adaptive.measured(raw, item, dict(item, **record), mode)


if __name__ == "__main__":
    unittest.main()
