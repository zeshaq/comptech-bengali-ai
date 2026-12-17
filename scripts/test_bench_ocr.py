"""CPU checks for the offline OCR benchmark. Run unittest discover -s scripts."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import bench_ocr as bench


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.inputs = self.root / "input"
        self.inputs.mkdir()
        (self.inputs / "a.png").write_bytes(b"sample")
        self.row = {"id": "one", "img": "a.png", "ref": "গোপন"}

    def records(self, *rows, limit=None):
        (self.inputs / "manifest.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        return bench.load_records(self.inputs, limit)

    def test_input_hash_and_limit(self):
        row, = self.records(self.row, dict(self.row, id="two"), limit=1)
        self.assertEqual(row["image_sha256"], hashlib.sha256(b"sample").hexdigest())
        self.assertEqual(row["ref"], self.row["ref"])
        (self.inputs / "a.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.records(row)

    def test_reject_incomplete_or_ambiguous_manifests(self):
        for rows in [[], [self.row, self.row], [dict(self.row, id=None)], [dict(self.row, id=" ")]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.records(*rows)

    def test_reject_outside_images(self):
        outside = self.root / "outside"
        outside.write_bytes(b"x")
        (self.inputs / "link").symlink_to(outside)
        for path in ("link", "../outside", str(self.inputs / "a.png"), "missing"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.records(dict(self.row, img=path))

    def test_reject_snapshot_drift(self):
        folder = self.root / "sample" / "abc"
        folder.mkdir(parents=True)
        model = folder / "model.safetensors"
        model.write_bytes(b"weights")
        digest = hashlib.sha256(b"model.safetensors\0" + hashlib.sha256(b"weights").digest()).hexdigest()
        snap = bench.Snapshot("org/sample", "abc", digest)
        self.assertEqual(bench.verify_snapshot(self.root, snap), folder)
        (folder / "custom.py").write_text("")
        with self.assertRaises(ValueError):
            bench.verify_snapshot(self.root, snap)
        (folder / "custom.py").unlink()
        model.write_bytes(b"WEIGHTS")
        with self.assertRaises(ValueError):
            bench.verify_snapshot(self.root, snap)

    def test_configuration(self):
        rope = dict(rope_type="default", rope_theta=500000, mrope_section=[16, 24, 24])
        config = SimpleNamespace(vision_config=SimpleNamespace(return_dict=False),
                                 text_config=SimpleNamespace(rope_parameters=rope, head_dim=128))
        bench.configure(config)
        self.assertTrue(config.vision_config.return_dict)
        self.assertEqual(rope["mrope_section"], [16, 24, 24])
        rope["mrope_section"] = [24, 24, 16]
        with self.assertRaises(ValueError):
            bench.configure(config)

    def test_loader_uses_local_processor_and_fails_on_missing_weights(self):
        tr = Mock()
        tr.AutoConfig.from_pretrained.return_value.text_config = SimpleNamespace(
            rope_parameters=dict(rope_type="default", rope_theta=500000, mrope_section=[16, 24, 24]),
            head_dim=128,
        )
        load = tr.PaddleOCRVLForConditionalGeneration.from_pretrained
        load.return_value = Mock(), dict(missing_keys=["a"])
        with self.assertRaisesRegex(RuntimeError, "missing_keys"):
            bench.load_model(self.root, Mock(), tr)
        for function in [load, tr.AutoConfig.from_pretrained, tr.AutoProcessor.from_pretrained]:
            self.assertIs(function.call_args.kwargs["trust_remote_code"], False)
            self.assertIs(function.call_args.kwargs["local_files_only"], True)
        self.assertIs(load.call_args.kwargs["use_safetensors"], True)
        self.assertEqual(tr.AutoProcessor.from_pretrained.return_value.tokenizer.padding_side, "left")

    def test_image_precedes_fixed_prompt(self):
        image = object()
        self.assertEqual(bench.conversation(image), [{"role": "user", "content": [
            {"type": "image", "image": image}, {"type": "text", "text": "OCR:"},
        ]}])

    def test_decode_excludes_padding_and_counts_eos(self):
        processor = Mock()
        processor.decode.return_value = " বাংলা\n"
        row = bench.decode(processor, [42, 2, 0, 0])
        self.assertEqual(row, dict(raw_hyp=" বাংলা\n", hyp="বাংলা", tokens=2, truncated=False))
        processor.decode.assert_called_once_with([42, 2], skip_special_tokens=True)
        self.assertFalse(bench.decode(processor, [4] * 255 + [2])["truncated"])
        self.assertTrue(bench.decode(processor, [4] * 256)["truncated"])
        with self.assertRaises(ValueError):
            bench.decode(processor, [42])

    def test_rates_include_partial_batch_and_use_wall_time(self):
        stats = bench.summarize([
            dict(n=4, tokens=6, seconds=2, generate_seconds=1.5),
            dict(n=1, tokens=3, seconds=1, generate_seconds=.5),
        ])
        self.assertEqual(stats["images_per_second"], 5 / 3)
        self.assertEqual(stats["tokens_per_second"], 3)
        self.assertEqual(stats["batch_p95_seconds"], 2)
        self.assertEqual(stats["generate_seconds"], 2)


if __name__ == "__main__":
    unittest.main()
