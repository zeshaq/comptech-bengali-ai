"""Only invented pixels, with optional CPU Torch exercises of the actual CTC path."""
from contextlib import ExitStack, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import ink
import read_fields as fields


class Inputs(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.input = root / "inputs"
        self.input.mkdir()
        self.args = SimpleNamespace(input=self.input, out=root / "run", tag="syllable-27",
                                    mode="standard", batch=32, model=None,
                                    model_sha256=fields.MODELS["syllable-27"])

    def add(self, image, **kwargs):
        path = self.input / "temp.png"
        image.save(path, **kwargs)
        key = ink.digest(path)
        path.rename(self.input / (key + ".png"))
        return dict(img=key + ".png", id=key, image_sha256=key, width=image.width, height=image.height)

    def fill(self, *items):
        path = self.input / "manifest.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in items))
        self.args.input_sha256 = ink.digest(path)
        return path


class Geometry(Inputs):
    def test_replacing_gaps_preserves_original_zero_cut_regions_and_crops(self):
        rng = np.random.default_rng(1217)
        for h, w in ((4, 4), (17, 156), (48, 462), (256, 2048)):
            for repeats in (0, 1, 2, 10, 40):
                pixels = np.full((h, w), 245, dtype=np.uint8)
                for _ in range(repeats):
                    x, y = rng.integers(0, w), rng.integers(0, h)
                    pixels[y:y+6, x:x+5] = 12
                original = ink.Line.observe(pixels)
                a, b = (fields.observe(pixels, mode) for mode in fields.MODES)
                self.assertIs(type(a), ink.Line)
                self.assertEqual(a.gaps, original.gaps)
                self.assertEqual((b.gaps, list(b.contexts())), ([], []))
                np.testing.assert_array_equal(a.ink, b.ink)
                self.assertIs(a.pixels, b.pixels)
                self.assertEqual(a.extent, b.extent)
                expected = original.regions([False] * len(original.gaps))
                self.assertEqual(b.regions([]), expected)
                self.assertEqual(expected, [list(a.extent)] if a.extent else [])
                for box in expected:
                    x, n = original.word(box)
                    y, m = b.word(box)
                    self.assertEqual(n, m)
                    self.assertEqual(x.tobytes(), y.tobytes())
        with self.assertRaises(ValueError):
            fields.observe(pixels, "unknown")

    def test_uniform_or_faint_field_does_not_create_a_box(self):
        for dark, light in ((10, 10), (255, 255), (181, 232)):
            pixels = np.full((12, 48), light, np.uint8)
            pixels[:6, 2:10] = pixels[2:9, 31:40] = dark
            for mode in fields.MODES:
                line = fields.observe(pixels, mode)
                self.assertEqual((line.extent, line.gaps, line.regions([])), ((), [], []))

    def test_extreme_widths_and_rounding(self):
        rows = []
        for widths in ((244, 245, 248), (), (249, 2048)):
            words = []
            for width in widths:
                x = np.full((28, width), 250, np.uint8)
                x[0, 0] = x[-1, -1] = 15
                line = fields.observe(x, "field")
                box, = line.regions([])
                self.assertEqual(box, [0, 0, width, 28])
                self.assertEqual(line.word(box)[1], 63 if width == 244 else 64)
                words.append(dict(box=box))
            rows.append(dict(words=words))
        self.assertEqual(fields.widths(rows), dict(wide_fields=1, wide_regions=2, max_frame_regions=4))

    def test_opaque_grayscale_rgb_and_rejections(self):
        gray = Image.new("L", (40, 8), 180)
        gray.putpixel((0, 0), 11)
        rgb = Image.new("RGB", (32, 24), (10, 190, 121))
        a, b = self.add(gray), self.add(rgb)
        self.fill(a, b)
        self.assertEqual(fields.validate(self.args), [a, b])
        x, colored = fields.load_image(self.input, a)
        self.assertFalse(colored)
        np.testing.assert_array_equal(x, ink.load_image(self.input, a))
        x, colored = fields.load_image(self.input, b)
        self.assertTrue(colored)
        np.testing.assert_array_equal(x, np.asarray(rgb.convert("L")))
        for item in (self.add(gray.convert("RGBA")), self.add(gray, transparency=180),
                     self.add(gray, format="JPEG"), dict(a, width=8),
                     self.add(gray, save_all=True, append_images=[Image.new("L", gray.size, 0)])):
            with self.assertRaises(ValueError):
                fields.load_image(self.input, item)
        (self.input / a["img"]).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            fields.load_image(self.input, a)

    def test_only_blind_pinned_inputs(self):
        item = self.add(Image.new("L", (32, 60), 214))
        for rows in ([], [item, item], [dict(item, width=32.)], [dict(item, height=257)],
                     [dict(item, width=2049)], [dict(item, height=3)], [dict(item, label="hidden")],
                     [dict(item, img="../bad.png")], [dict(item, image_sha256="0"*64)]):
            self.fill(*rows)
            with self.assertRaises(ValueError):
                fields.validate(self.args)
        path = self.fill(item)
        for k, v in (("input_sha256", "0"*64), ("batch", 1), ("mode", "other"), ("tag", "first-25"),
                     ("model_sha256", fields.MODELS["numbers42-mixed-1218"]), ("out", self.input)):
            with patch.object(self.args, k, v), self.assertRaises(ValueError):
                fields.validate(self.args)
        path.write_text('{"height":60,' + path.read_text()[1:])
        self.args.input_sha256 = ink.digest(path)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            fields.validate(self.args)
        self.fill(item)
        (self.input / "labels").touch()
        with self.assertRaises(ValueError):
            fields.validate(self.args)

    def test_partial_batch_order_and_encoding(self):
        items = [self.add(Image.new("RGB" if i % 2 else "L", (45 + i, 14), "white")) for i in range(33)]
        seen = []
        self.fill(*items)

        def predict(lines):
            seen.append(len(lines))
            return [[] for _ in lines]

        sync = Mock()
        result, times, rgb = fields.collect(self.input, fields.validate(self.args), "field", predict, sync)
        self.assertEqual((seen, len(times), sync.call_count, rgb), ([32, 1], 2, 2, 16))
        self.assertEqual(result, [dict(item, words=[]) for item in items])
        with self.assertRaises(ValueError):
            fields.collect(self.input, items, "standard", lambda lines: [], sync)


@unittest.skipUnless(find_spec("torch") and find_spec("safetensors"), "Needs lab Torch")
class OriginalPath(Inputs):
    def test_predictor_and_standard_output_bytes(self):
        import torch
        import read_scratch as original
        import scratch_net

        self.assertEqual(len(fields.sources(original, scratch_net)), 4)
        with patch.dict(fields.PINS, {"ink.py": "a"*64}), self.assertRaises(ValueError):
            fields.sources(original, scratch_net)
        clips = np.full((32, 311), 230, dtype=np.uint8)
        clips[:20, :40] = 13
        clips[12:29, -16:] = 22
        items = [self.add(Image.fromarray(clips)), self.add(Image.new("L", (40, 30), 255))]
        self.fill(*items)

        def forward(x):
            logits = torch.zeros(len(x), 64, 3)
            logits[:, :, 0] = 8.
            logits[:, 2, 1] = logits[:, 4, 1] = 16.
            return logits

        model = SimpleNamespace(training=False, alphabet="৭7", reader=forward,
                                cuts=Mock(side_effect=lambda x, widths: torch.zeros_like(widths)))
        config = dict(stage="invented", scripts={})
        with ExitStack() as stack:
            # Only the device and checkpoint load are simulated. The original
            # region packing, CTC alignments, greedy text and bytes run on CPU.
            cpu = torch.device("cpu")
            stack.enter_context(patch.object(torch, "device", return_value=cpu))
            cuda = stack.enter_context(patch.object(torch, "cuda"))
            cuda.device_count.return_value = 1
            cuda.get_device_name.return_value = "NVIDIA L40S"
            cuda.get_device_properties.return_value = SimpleNamespace(uuid="unit-test")
            cuda.max_memory_reserved.return_value = cuda.max_memory_allocated.return_value = 2048
            stack.enter_context(patch.object(torch, "__version__", "2.8.0+cu128"))
            stack.enter_context(patch.object(torch.version, "cuda", "12.8"))
            stack.enter_context(patch.object(torch, "manual_seed"))
            stack.enter_context(patch.object(torch, "backends", Mock()))
            torch.backends.cudnn.allow_tf32 = True
            stack.enter_context(patch.object(original, "load", return_value=(model, config)))
            stack.enter_context(redirect_stdout(StringIO()))
            original.run(self.args)
            raw = (self.args.out / "predictions.jsonl").read_bytes()
            self.args.out = self.args.out.parent / "standard"
            fields.run(self.args)
            self.assertEqual((self.args.out / "predictions.jsonl").read_bytes(), raw)
            standard = [json.loads(b) for b in raw.splitlines()]
            self.assertEqual([w["box"] for w in standard[0]["words"]], [[0, 0, 40, 20], [295, 12, 311, 29]])
            self.assertTrue(model.cuts.called)
            model.cuts.reset_mock()
            self.args.mode = "field"
            self.args.out = self.args.out.parent / "field"
            fields.run(self.args)
            model.cuts.assert_not_called()
            a, b = [json.loads(x) for x in (self.args.out / "predictions.jsonl").read_bytes().splitlines()]
            word, = a["words"]
            self.assertEqual((word["box"], word["text"], b["words"]), ([0, 0, 311, 29], "৭৭", []))
            self.assertTrue(0 < word["score"] <= 1)
            summary = json.loads((self.args.out / "summary.json").read_bytes())
            self.assertEqual(summary["predictions_sha256"], ink.digest(self.args.out / "predictions.jsonl"))
            self.assertEqual(summary["script_sha256"], ink.digest(Path(fields.__file__)))
            self.assertEqual([summary[k] for k in ("n", "rgb", "regions", "wide_fields", "wide_regions",
                                                  "max_frame_regions")], [2, 0, 1, 1, 1, 1])


if __name__ == "__main__":
    unittest.main()
