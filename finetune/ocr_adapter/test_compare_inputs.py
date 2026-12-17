"""Reject incomplete, incomparable or changed trial evidence."""

import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from compare_inputs import compare, same_weights


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        self.args = (root, root / "serial", root / "prefetch")
        shared = dict(base_revision="pinned", sources=[["bps"]], torch="t", transformers="tr")
        audit = dict(shared, trainer_sha256="a" * 64)
        for mode in ("serial", "prefetch"):
            folder = root / mode
            folder.mkdir()
            info = dict(mode=mode, script_sha256="b" * 64)
            config = dict(shared, input_pipeline=info, scripts={"train.py": "a" * 64},
                          gpu_uuid="test", trainable=1, examples=1, epochs=1, steps=1)
            phase = dict(images=1, batches=1, peak_batch_bytes=42, encoder_threads=4)
            timing = dict(order_sha256="c" * 64, phases=dict(train=phase, dev=phase))
            audit[mode] = dict(timing, metadata=info, tensors_sha256="d" * 64)
            epoch = dict(epoch=1, train_nll=0.5, dev_nll={"bps": 0.4}, targets=1, paper_targets=0)
            result = dict(config, input_timing=timing, metrics=[epoch],
                          adapter_sha256=hashlib.sha256(b"test").hexdigest(),
                          seconds=3.0 if mode == "serial" else 2.0)
            (folder / "config.json").write_text(json.dumps(config))
            (folder / "training.json").write_text(json.dumps(result))
            (folder / "adapter.safetensors").write_bytes(b"test")
        (root / "inputs.json").write_text(json.dumps(audit))

    @unittest.skipUnless(find_spec("torch") and find_spec("safetensors"), "requires the OCR environment")
    def test_adapter_bytes_and_metadata(self):
        import torch
        from safetensors.torch import save_file

        left, right = self.root / "a", self.root / "b"
        metadata = {"base_revision": "test", "format": "ocr-lora-1"}
        config = {"base_revision": "test", "trainable": 2}
        for path in (left, right):
            save_file({"proj": torch.tensor([1., 0.])}, path, metadata=metadata)
        self.assertTrue(same_weights(left, right, config))
        with self.assertRaisesRegex(ValueError, "adapter target"):
            same_weights(left, right, dict(config, vision_tail=0))
        save_file({"proj": torch.tensor([1., -0.])}, right, metadata=metadata)
        self.assertFalse(same_weights(left, right, config))
        save_file({"proj": torch.tensor([1., 0.])}, right)
        with self.assertRaisesRegex(ValueError, "metadata"):
            same_weights(left, right, config)

    @patch("compare_inputs.same_weights")
    def test_exact_completion_and_tensor_identity(self, identical):
        identical.return_value = True
        self.assertEqual(compare(*self.args)["speedup"], 1.5)
        identical.return_value = False
        with self.assertRaisesRegex(ValueError, "tensor"):
            compare(*self.args)
        with self.assertRaisesRegex(ValueError, "pipeline"):
            compare(self.root, *reversed(self.args[1:]))

    @patch("compare_inputs.same_weights", return_value=True)
    def test_mismatches(self, _):
        for file, path, changed in (
            ("inputs.json", ["prefetch", "tensors_sha256"], "0" * 64),
            ("inputs.json", ["serial", "order_sha256"], ""),
            ("prefetch/training.json", ["input_timing", "order_sha256"], "0" * 64),
            ("serial/training.json", ["input_timing", "phases", "dev", "images"], 0),
            ("serial/training.json", ["seconds"], True),
            ("serial/training.json", ["metrics"], []),
            ("serial/training.json", ["metrics", 0, "train_nll"], 0.501),
            ("serial/training.json", ["adapter_sha256"], "0" * 64),
            ("prefetch/config.json", ["gpu_uuid"], "another"),
        ):
            with self.subTest(path=path):
                src = self.root / file
                original = src.read_text()
                data = item = json.loads(original)
                for key in path[:-1]:
                    item = item[key]
                item[path[-1]] = changed
                src.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    compare(*self.args)
                src.write_text(original)
