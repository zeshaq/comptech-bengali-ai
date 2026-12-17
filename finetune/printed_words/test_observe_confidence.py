"""Synthetic CPU checks of the observation hook and original prediction projection."""
from contextlib import ExitStack
from importlib.util import find_spec
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(all(find_spec(p) for p in ("torch", "safetensors", "numpy", "PIL")), "Needs lab Torch")
class Observe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import observe_confidence as obs
        cls.obs = obs

    def fake(self):
        torch = self.obs.torch

        class Gap(torch.nn.Module):
            def forward(self, masks, widths):
                return widths - .5

        def characters(batch):
            out = torch.zeros(len(batch), 64, 3)
            out[:, :, 0] = 8.
            out[::2, 2, 1] = 19.
            out[::2, 4, 1] = 19.
            return out

        return SimpleNamespace(training=False, alphabet="৭7", cuts=Gap(), reader=characters)

    def sample(self, bg=240):
        image = self.obs.np.full((24, 96), bg, dtype="uint8")
        # All strokes have height 16. Gaps of 4, 8 and 16 give -.25, 0 and .5.
        for start, end in [(6, 15), (19, 27), (35, 43), (59, 74)]:
            image[4:20, start:end] = 20
        return self.obs.Line.observe(image)

    def test_same_words_and_signed_gaps(self):
        o, model = self.obs, self.fake()
        blank = o.Line.observe(o.np.full((20, 42), 240, dtype="uint8"))
        one = blank.pixels.copy()
        one[4:9, 2:7] = 0
        batch = [blank, self.sample(), o.Line.observe(one), self.sample(210)]
        expected = o.read.predict(model, batch, "cpu")
        result = o.observe(model, batch, "cpu")
        self.assertEqual([r["words"] for r in result], expected)
        self.assertEqual(result[0], dict(words=[], gaps=[], contrast=0, extent=[]))
        self.assertEqual(result[2]["gaps"], [])
        self.assertEqual(result[2]["extent"], [2, 4, 7, 9])
        self.assertEqual(result[1]["extent"], [6, 4, 74, 20])
        self.assertEqual([r["contrast"] for r in result], [0, 220, 240, 190])
        self.assertEqual([w["text"] for w in result[1]["words"]], ["৭৭", "", "৭৭"])
        for i in (1, 3):
            self.assertEqual(result[i]["gaps"], [[15, 19, -.25], [27, 35, 0.], [43, 59, .5]])
            self.assertEqual([w["box"] for w in result[i]["words"]],
                             [[6, 4, 27, 20], [35, 4, 43, 20], [59, 4, 74, 20]])
        self.assertFalse(model.cuts._forward_hooks)
        self.assertEqual(o.observe(model, [blank], "cpu"), [result[0]])

    def test_multiple_gap_chunks_preserve_images(self):
        o, model = self.obs, self.fake()
        lines = []
        for step in (2, 3):
            image = o.np.full((12, 1800), 240, dtype="uint8")
            image[1:11, ::step] = 15
            lines.append(o.Line.observe(image))
        seen = []
        outside = model.cuts.register_forward_hook(lambda m, a, out: seen.append(len(out)))
        try:
            observed = o.observe(model, lines, "cpu")
            self.assertEqual(seen, [1024, 474])
            self.assertEqual(len(model.cuts._forward_hooks), 1)
        finally:
            outside.remove()
        for row, line, value in zip(observed, lines, (-.4, -.3), strict=True):
            self.assertEqual([tuple(gap[:2]) for gap in row["gaps"]], line.gaps)
            for gap in row["gaps"]:
                self.assertAlmostEqual(gap[2], value)
            self.assertEqual(len(row["words"]), 1)

    def test_hook_removed_even_after_failure(self):
        o, model = self.obs, self.fake()
        with patch.object(model, "reader", side_effect=RuntimeError("fixture")):
            with self.assertRaisesRegex(RuntimeError, "fixture"):
                o.observe(model, [self.sample()], "cpu")
        self.assertFalse(model.cuts._forward_hooks)
        with patch.object(o.read, "predict", return_value=[[]]):
            with self.assertRaisesRegex(ValueError, "Missing or invalid"):
                o.observe(model, [self.sample()], "cpu")
        with patch.object(model.cuts, "forward", return_value=o.torch.zeros(2)):
            with self.assertRaisesRegex(ValueError, "Unexpected gap"):
                o.observe(model, [self.sample()], "cpu")
        self.assertFalse(model.cuts._forward_hooks)

    def test_bound_inputs_only(self):
        o = self.obs
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "inputs"
            folder.mkdir()
            path = folder / "manifest.jsonl"
            path.write_text('{"id":"bad","img":"x","label":"forbidden"}\n')
            (folder / "x").touch()
            args = SimpleNamespace(input=folder, input_sha256=o.digest(path), out=Path(tmp) / "out",
                                   model_sha256=o.MODEL, tag=o.TAG, batch=o.BATCH)
            with self.assertRaisesRegex(ValueError, "blind image"):
                o.validate(args)
            for key, wrong in (("tag", "other"), ("model_sha256", "f"*64), ("batch", 64)):
                with patch.object(args, key, wrong), self.assertRaisesRegex(ValueError, "checkpoint"):
                    o.validate(args)
            with patch.dict(o.PINS, {"ink.py": "f"*64}), self.assertRaisesRegex(ValueError, "prediction code"):
                o.scripts()
            with patch.object(args, "out", folder), self.assertRaisesRegex(ValueError, "fresh"):
                o.validate(args)
            with patch.object(args, "input_sha256", "e"*64), self.assertRaisesRegex(ValueError, "manifest"):
                o.validate(args)

    def test_end_to_end_original_byte_projection(self):
        from PIL import Image
        o, model = self.obs, self.fake()
        torch = o.torch
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            folder = root / "inputs"
            folder.mkdir()
            rows = []
            for i in range(33):
                image = folder / "input.png"
                Image.fromarray(self.sample(190 + i).pixels).save(image)
                key = o.digest(image)
                image.rename(folder / (key + ".png"))
                rows.append(dict(id=key, image_sha256=key, img=key + ".png", width=96, height=24))
            path = folder / "manifest.jsonl"
            path.write_bytes(b"".join(o.encode(row) for row in rows))
            for filename in ("training.json", "config.json"):
                (root / filename).write_text("{}")
            args = SimpleNamespace(model=root, input=folder, input_sha256=o.digest(path), out=root / "run",
                                   model_sha256=o.MODEL, tag=o.TAG, batch=o.BATCH)
            cfg = dict(stage="unit", scripts={}, extension={"mode": "syllables"})
            cpu = torch.device("cpu")
            cuda = stack.enter_context(patch.object(torch, "cuda"))
            cuda.device_count.return_value = 1
            cuda.get_device_name.return_value = "NVIDIA L40S"
            cuda.get_device_properties.return_value = SimpleNamespace(uuid="unit")
            cuda.max_memory_reserved.return_value = cuda.max_memory_allocated.return_value = 2048
            stack.enter_context(patch.object(torch, "__version__", "2.8.0+cu128"))
            stack.enter_context(patch.object(torch, "device", return_value=cpu))
            stack.enter_context(patch.object(torch, "manual_seed"))
            stack.enter_context(patch.object(o.read, "load", return_value=(model, cfg)))
            stack.enter_context(patch("sys.stdout", new=io.StringIO()))
            o.read.run(args)
            original = (args.out / "predictions.jsonl").read_bytes()
            args.out = root / "observed"
            o.run(args)
            self.assertEqual({p.name for p in args.out.iterdir()}, {"observations.jsonl", "summary.json"})
            observed = args.out / "observations.jsonl"
            info = json.loads((args.out / "summary.json").read_bytes())
            self.assertEqual(info["observations_sha256"], o.digest(observed))
            self.assertEqual(info["predictions_sha256"], o.sha256(original).hexdigest())
            self.assertEqual(info["scripts"], o.scripts())
            self.assertEqual((info["input_sha256"], info["model_sha256"]), (args.input_sha256, o.MODEL))
            self.assertEqual((info["n"], info["regions"], info["gaps"]), (33, 99, 99))
            self.assertEqual(len(info["batch_seconds"]), 2)
            projection = []
            for src, line in zip(rows, observed.read_bytes().splitlines(), strict=True):
                row = json.loads(line)
                self.assertEqual(set(row), o.KEYS | {"gaps", "words", "extent", "contrast"})
                self.assertEqual({k: row[k] for k in o.KEYS}, src)
                projection.append(o.encode(dict(src, words=row["words"])))
            self.assertEqual(b"".join(projection), original)
            self.assertFalse(model.cuts._forward_hooks)


if __name__ == "__main__":
    unittest.main()
