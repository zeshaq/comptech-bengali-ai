"""Offline CPU checks. The full parity trial is bound to the lab stack."""
from importlib.util import find_spec
from types import SimpleNamespace
import unittest

from bench_ocr_offsets import Boundaries, attach


class OffsetTests(unittest.TestCase):
    def test_fail_closed_before_reading_pixels(self):
        record = Boundaries(None)
        grid = SimpleNamespace(shape=(1,), ndim=1)
        for backend, training, args, kwargs in [
            ("eager", False, (), {}), ("sdpa", True, (), {}), ("sdpa", False, (1,), {}),
            ("sdpa", False, (), dict(cu_seqlens=None)), ("sdpa", False, (), dict(grid_thw=grid)),
        ]:
            encoder = SimpleNamespace(config=SimpleNamespace(_attn_implementation=backend), training=training)
            with self.assertRaises(ValueError):
                record(encoder, args, kwargs)
        self.assertEqual(record.stats["forwards"], 0)
        with self.assertRaises(ValueError):
            record.projector(encoder, (None, grid), {})

    @unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs lab environment")
    def test_offsets_match_pinned_vision_and_projector(self):
        import torch
        import transformers as tr

        if torch.__version__ != "2.8.0+cu128" or tr.__version__ != "5.14.1":
            self.skipTest("requires benchmark software pins")
        torch.manual_seed(42)
        config = tr.PaddleOCRVLConfig(
            vision_config=dict(hidden_size=32, intermediate_size=48, num_attention_heads=2,
                               num_hidden_layers=27, image_size=56, patch_size=14),
            text_config=dict(hidden_size=32, intermediate_size=48, vocab_size=50, num_hidden_layers=1,
                             num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                             rope_parameters=dict(rope_type="default", rope_theta=500000,
                                                  mrope_section=[2, 3, 3])))
        config.vision_config.return_dict = True
        model = tr.PaddleOCRVLForConditionalGeneration(config).eval()
        with torch.inference_mode():
            for sizes in ([[1, 4, 6], [1, 4, 2]], [[1, 2, 2]]):
                grids = torch.tensor(sizes)
                count = int(grids.prod(1).sum())
                pixels = torch.randn(count, 3, 14, 14)
                expected = model.get_image_features(pixels, grids, return_dict=True).pooler_output
                for projector in (False, True):
                    handles, stats = attach(model, projector)
                    try:
                        actual = model.get_image_features(pixels, grids, return_dict=True).pooler_output
                        self.assertEqual(stats["forwards"], 1)
                        self.assertEqual(stats["images"], len(sizes))
                        self.assertEqual(stats["patches"], count)
                        self.assertEqual(stats["projections"], int(projector))
                        self.assertTrue(torch.equal(expected.view(torch.uint8), actual.view(torch.uint8)))
                    finally:
                        for handle in handles:
                            handle.remove()
                encoder = model.model.visual.vision_model.encoder
                for invalid in ([0, 4, 4], [0, 4, 12], [1, 2, 4]):
                    bad = Boundaries(lambda grid: torch.tensor(invalid))
                    with self.assertRaisesRegex(ValueError, "boundaries"):
                        bad(encoder, (), dict(grid_thw=torch.ones((2, 3)), inputs_embeds=torch.empty(4, 32)))


if __name__ == "__main__":
    unittest.main()
