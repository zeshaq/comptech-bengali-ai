"""Small in-memory checks. Run in the OCR environment, no GPU or weights needed."""
import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

import adapter
import train
from prepare import split_bps


def mock_model():
    torch.manual_seed(42)
    model = nn.Module()
    model.model = nn.Module()
    decoder = model.model.language_model = nn.Module()
    decoder.layers = nn.ModuleList(nn.Module() for _ in range(18))
    for layer in decoder.layers:
        layer.self_attn = nn.Module()
        for name in adapter.PROJECTIONS:
            setattr(layer.self_attn, name, nn.Linear(7, 8, bias=False))
    return model


def mock_vision_model():
    model = mock_model()
    visual = model.model.visual = nn.Module()
    vision = visual.vision_model = nn.Module()
    encoder = vision.encoder = nn.Module()
    encoder.layers = nn.ModuleList(nn.Module() for _ in range(27))
    for layer in encoder.layers:
        layer.self_attn = nn.Module()
        for name in adapter.VISION_PROJECTIONS:
            setattr(layer.self_attn, name, nn.Linear(5, 6))
    return model


class AdapterTests(unittest.TestCase):
    def test_original_text_initialization_unchanged(self):
        without, with_tail = mock_vision_model(), mock_vision_model()
        torch.manual_seed(1217)
        control = adapter.attach(without)
        torch.manual_seed(1217)
        augmented = adapter.attach(with_tail, True)
        self.assertEqual(len(control), 144)
        for name, tensor in control.items():
            self.assertTrue(torch.equal(tensor, augmented[name]))

    def test_vision_targets_and_merge(self):
        model = mock_vision_model()
        layers = model.model.visual.vision_model.encoder.layers
        params = adapter.attach(model, True)
        self.assertEqual(len(params), 2 * (18 + 4) * 4)
        self.assertFalse(layers[-5].self_attn.q_proj.weight.requires_grad)
        self.assertIsInstance(layers[-4].self_attn.q_proj, adapter.LowRank)
        self.assertFalse(layers[-1].self_attn.out_proj.base.bias.requires_grad)
        self.assertFalse(any(t.requires_grad for t in layers[:-4].parameters()))
        with self.assertRaisesRegex(ValueError, "missing vision"):
            adapter.check_vision_grads(params)
        x = torch.randn(2, 5)
        outputs = [getattr(layer.self_attn, name)(x) for layer in layers[-4:]
                   for name in adapter.VISION_PROJECTIONS]
        sum(t.sum() for t in outputs).backward()
        adapter.check_vision_grads(params)
        with torch.no_grad():
            for layer in layers[-4:]:
                for name in adapter.VISION_PROJECTIONS:
                    getattr(layer.self_attn, name).up.normal_()
        expected = layers[-1].self_attn.out_proj(x)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / "adapter.safetensors"
            with self.assertRaisesRegex(ValueError, "format disagree"):
                adapter.save(params, path, "base")
            adapter.save(params, path, "base", True)
            summary = dict(base_revision="base", adapter_sha256=adapter.digest(path))
            info = directory / "training.json"
            info.write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, "metadata"):
                adapter.merge(mock_vision_model(), directory, "base")
            info.write_text(json.dumps(dict(summary, vision_tail=True)))
            merged = mock_vision_model()
            adapter.merge(merged, directory, "base")
            projection = merged.model.visual.vision_model.encoder.layers[-1].self_attn.out_proj
            self.assertIsInstance(projection, nn.Linear)
            torch.testing.assert_close(projection(x), expected, atol=1e-5, rtol=1e-5)

    def test_vision_depth_and_gradient_validation(self):
        model = mock_vision_model()
        model.model.visual.vision_model.encoder.layers.pop(-1)
        with self.assertRaisesRegex(ValueError, "27 vision"):
            adapter.attach(model, True)
        model = mock_vision_model()
        params = adapter.attach(model, True)
        for key, param in params.items():
            if key.startswith("model.visual."):
                param.grad = torch.zeros_like(param)
        with self.assertRaisesRegex(ValueError, "invalid vision"):
            adapter.check_vision_grads(params)

    def test_old_mixed_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "manifest.jsonl").write_text("[]")
            with self.assertRaisesRegex(ValueError, "split"):
                train.load_split(folder, train.REHEARSAL[0][2])
            with self.assertRaisesRegex(ValueError, "requires"):
                train.partitions(folder, rehearsal=False, full=True)

    def test_fields_confined_to_a_separate_training_mix(self):
        with self.assertRaisesRegex(ValueError, "require"):
            train.partitions(Path("/absent"), False, fields=True)
        blank, text = dict(split="negative", ref=""), dict(split="synthetic", ref="০৪")
        train.validate_label(blank, "paper")
        train.validate_label(text, "paper", True)
        for row, group, ink in [(text, "paper", False), (blank, "bn", True),
                                (dict(text, ref=""), "paper", True),
                                (dict(blank, ref="৫"), "paper", True)]:
            with self.assertRaises(ValueError):
                train.validate_label(row, group, ink)
        rows = [dict(img="train/a"), dict(img="rehearsal/train/b"),
                dict(text, img="paper/train/c"), dict(blank, img="paper/train/d")]
        sources = [train.BPS, train.REHEARSAL[0], ("paper", "paper/train", train.FIELD_SHA)]
        self.assertEqual(train.probes(rows, sources), [rows[0], rows[1], rows[3], rows[2]])

    def test_masks_prompt_and_left_padding_but_includes_eos(self):
        x = torch.tensor([[0, 7, 8, 9, 2], [7, 8, 9, 10, 2]])
        mask = train.target_mask(x, [[9], [9, 10]])
        self.assertEqual(x[mask].tolist(), [9, 2, 9, 10, 2])
        with self.assertRaises(ValueError):
            train.target_mask(x, [[8], [9, 10]])

    def test_empty_paper_supervises_only_eos(self):
        ids = torch.tensor([[0, 7, 9, 2], [7, 8, 9, 2]])
        mask = train.target_mask(ids, [[], [9]])
        self.assertEqual(ids[mask].tolist(), [2, 9, 2])

    def test_writer_separation(self):
        def split(writer, test=False):
            return split_bps(dict(writer=str(writer), page=f"bps_{writer}", bucket="digits"), test)
        self.assertEqual(split(21), "dev")
        self.assertEqual(split(22), "train")
        self.assertEqual(split(25, True), "bps")
        for writer, test in [(20, False), (21, True), (22, True)]:
            with self.assertRaises(ValueError):
                split(writer, test)

    def test_identity_freeze_and_round_trip(self):
        model = mock_model()
        x = torch.randn(3, 7)
        attn = model.model.language_model.layers[0].self_attn
        before = attn.q_proj(x)
        params = adapter.attach(model)
        self.assertEqual(len(params), 18 * 4 * 2)
        torch.testing.assert_close(attn.q_proj(x), before)
        attn.q_proj(x).sum().backward()
        self.assertIsNone(attn.q_proj.base.weight.grad)
        self.assertGreater(attn.q_proj.up.grad.abs().sum().item(), 0)
        with torch.no_grad():
            attn.q_proj.up.normal_()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / "adapter.safetensors"
            adapter.save(params, path, "v1")
            (directory / "training.json").write_text(json.dumps(dict(
                base_revision="v1", adapter_sha256=adapter.digest(path))))
            merged = mock_model()
            adapter.merge(merged, directory, "v1")
            q = merged.model.language_model.layers[0].self_attn.q_proj
            self.assertIsInstance(q, nn.Linear)
            torch.testing.assert_close(q(x), attn.q_proj(x))
            before_retry = q.weight.clone()
            with self.assertRaisesRegex(ValueError, "already applied"):
                adapter.merge(merged, directory, "v1")
            torch.testing.assert_close(q.weight, before_retry)
            with self.assertRaises(ValueError):
                adapter.merge(mock_model(), directory, "base")
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                adapter.merge(mock_model(), directory, "v1")


if __name__ == "__main__":
    unittest.main()
