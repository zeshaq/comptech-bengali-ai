from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch") and find_spec("safetensors"), "Needs lab Torch")
class BlindRead(unittest.TestCase):
    def test_empty_lines_and_segments(self):
        import numpy as np
        from types import SimpleNamespace
        import torch
        from ink import Line
        from read_scratch import predict
        ink = np.full((48, 160), 240, np.uint8)
        blank = Line.observe(ink.copy())
        ink[10:33, 12:28] = 20
        ink[13:38, 50:90] = 28
        line = Line.observe(ink)

        def forward(batch):
            self.assertEqual(tuple(batch.shape), (2, 1, 32, 256))
            output = torch.zeros(2, 64, 3)
            output[:, :, 0] = 8.
            output[0, 2, 1] = 19.
            output[0, 4, 1] = 19.
            return output

        fake = SimpleNamespace(training=False, cuts=lambda x, w: w, reader=forward, alphabet="৭7")
        self.assertEqual(predict(fake, [blank], "cpu"), [[]])
        empty, words = predict(fake, [blank, line], "cpu")
        self.assertFalse(empty)
        self.assertEqual([w["text"] for w in words], ["৭৭", ""])
        self.assertEqual([w["box"] for w in words], [[12, 10, 28, 33], [50, 13, 90, 38]])
        self.assertTrue(all(0 < w["score"] < 1 for w in words))
        fake.training = True
        with self.assertRaises(ValueError):
            predict(fake, [line], "cpu")

    def test_does_not_silently_lose_cuts(self):
        import numpy as np
        from types import SimpleNamespace
        import torch
        from ink import Line
        from read_scratch import predict
        ink = np.full((48, 160), 220, np.uint8)
        ink[:30, 10:30] = 48
        ink[10:24, 110:140] = 20
        fake = SimpleNamespace(training=False, cuts=lambda x, w: torch.zeros(0))
        with self.assertRaises(ValueError):
            predict(fake, [Line.observe(ink)], "cpu")

    def test_complete_local_result_and_summary(self):
        from contextlib import ExitStack
        import io
        import json
        from pathlib import Path
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch
        from PIL import Image
        import read_scratch as read
        from ink import digest

        with tempfile.TemporaryDirectory() as d, ExitStack() as stack:
            folder = Path(d) / "inputs"
            folder.mkdir()
            image = folder / "blank.png"
            Image.new("L", (25, 12), 222).save(image)
            key = digest(image)
            image.rename(folder / (key + ".png"))
            info = dict(id=key, image_sha256=key, width=25, height=12, img=key + ".png")
            path = folder / "manifest.jsonl"
            path.write_text(json.dumps(info) + "\n")
            args = SimpleNamespace(model=None, out=Path(d) / "run", input=folder, model_sha256="7" * 64,
                                   input_sha256=digest(path), batch=32, tag="unit")
            cuda = stack.enter_context(patch.object(read.torch, "cuda"))
            cuda.device_count.return_value = 1
            cuda.get_device_name.return_value = "NVIDIA L40S"
            cuda.max_memory_reserved.return_value = cuda.max_memory_allocated.return_value = 2048
            stack.enter_context(patch.object(read.torch, "__version__", "2.8.0+cu128"))
            stack.enter_context(patch.object(read.torch, "manual_seed"))
            stack.enter_context(patch.object(read, "load", return_value=(None, dict(stage="unit", scripts={}))))
            stack.enter_context(patch.object(read, "predict", return_value=[[]]))
            stack.enter_context(patch("sys.stdout", new=io.StringIO()))
            read.run(args)
            summary = json.loads((args.out / "summary.json").read_bytes())
            self.assertEqual(summary["script_sha256"], digest(Path(read.__file__)))
            self.assertEqual(summary["predictions_sha256"], digest(args.out / "predictions.jsonl"))
            self.assertEqual(summary["regions"], 0)
