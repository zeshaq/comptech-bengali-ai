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


class AdapterTests(unittest.TestCase):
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
