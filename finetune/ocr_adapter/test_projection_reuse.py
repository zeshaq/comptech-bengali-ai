"""Packed projection reuse is allowed only inside the original frozen recipe."""
from importlib.util import find_spec
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import projection_reuse as reuse


class AuditTests(unittest.TestCase):
    def setUp(self):
        override = patch.multiple(reuse, CALLS=2, IMAGES=3)
        override.start()
        self.addCleanup(override.stop)
        self.grid = [[1, 2, 2], [1, 4, 2], [1, 4, 4]]
        self.ids = [("train", str(i), str(i)*64) for i in range(3)]
        self.audit = reuse.Schedule()
        self.audit.visit(self.ids[:2], self.grid[:2], ["x", "y"])
        self.audit.visit(self.ids[2:], self.grid[2:], ["z"])

    def second(self):
        self.audit.visit(self.ids[1:], self.grid[1:], ["y", "different"])
        self.audit.visit(self.ids[:1], self.grid[:1], ["x"])
        result = self.audit.result()
        return dict(result, profile={})

    def test_one_bad_slice_forces_whole_batch_recomputation(self):
        result = self.second()
        reuse.validate_audit(result, {})
        self.assertEqual(result["storage_bytes"], 7 * 2048)
        self.assertEqual(result["changed_images"], 1)
        self.assertEqual(result["eligible_batches"], 1)
        self.assertEqual(result["eligible_images"], 1)
        for changes in (dict(storage_bytes=1), dict(profile={"x": 2}), dict(eligible_images=2),
                        dict(changed_images=0), dict(eligible_batches=0), dict(second=[])):
            with self.assertRaises(ValueError):
                reuse.validate_audit(dict(result, **changes), {})

    def test_reject_bad_schedule(self):
        for ids, grid in ((self.ids[:1], [[1, 3, 3]]), (self.ids[:1], self.grid[1:2]),
                          ([self.ids[0]]*2, self.grid[:2]), ([("dev", "0", "0"*64)], self.grid[:1])):
            with self.assertRaises(ValueError):
                self.audit.visit(ids, grid, ["x"] * len(ids))
        with self.assertRaises(ValueError):
            self.audit.result()

    def test_check_dropout_and_freezing(self):
        layer = NS(self_attn=NS(attention_dropout=0., config=NS(_attn_implementation="sdpa")))
        param = NS(requires_grad=False)
        vision = NS(vision_model=NS(encoder=NS(layers=[layer] * 27)), parameters=lambda: [param])
        body = NS(visual=vision, projector=NS(merge_kernel_size=(2, 2), parameters=lambda: []))
        reuse.check_frozen(body)
        param.requires_grad = True
        with self.assertRaises(ValueError):
            reuse.check_frozen(body)
        param.requires_grad = False
        layer.self_attn.attention_dropout = .1
        with self.assertRaises(ValueError):
            reuse.check_frozen(body)

    @unittest.skipUnless(find_spec("torch"), "Requires lab Torch")
    def test_reuse_slices_and_recompute(self):
        import torch

        result = self.second()
        cache = reuse.Cache(result, torch)
        outputs = [NS(pooler_output=torch.full((n, 1024), i, dtype=torch.bfloat16))
                   for i, n in enumerate((3, 4, 6))]
        outputs[0].pooler_output[0] += 12
        with self.assertRaisesRegex(ValueError, "first-pass"):
            reuse.Cache(result, torch).apply(self.ids[1:], self.grid[1:], lambda: None)
        for i, section in enumerate((slice(0, 2), slice(2, 3), slice(1, 3), slice(0, 1))):
            value = cache.apply(self.ids[section], self.grid[section], lambda: outputs[i])
            if i < 3:
                self.assertIs(value, outputs[i])
                if not i:
                    outputs[i].pooler_output.zero_()
            else:
                self.assertTrue(torch.all(value.pooler_output == 12))
        self.assertEqual(cache.slab.untyped_storage().nbytes(), 7 * 2048)
        self.assertEqual(cache.summary(), dict(storage_bytes=7 * 2048, hits=1, training_hits=1, reused_images=1, live_calls=3))
        with self.assertRaises(ValueError):
            cache.apply(self.ids[:1], self.grid[:1], lambda: None)

    @unittest.skipUnless(find_spec("torch"), "Requires lab Torch")
    def test_model_forward_is_preserved_and_hook_restored(self):
        import torch

        class Model:
            training = True

            def get_image_features(self, pixels, grid, **kwargs):
                return NS(pooler_output=torch.ones(3, 1024, dtype=torch.bfloat16))

        inner = Model()
        model = NS(model=inner)
        prepared = NS(values=(NS(image_grid_thw=torch.tensor(self.grid[:2])), None))
        rows = [dict(id=k[1], image_sha256=k[2]) for k in self.ids[:2]]
        inputs = object.__new__(reuse.ReuseInputs)
        inputs.body, inputs.torch, inputs.cache = inner, torch, reuse.Cache(self.second(), torch)
        inputs.loss = lambda m, *_: m.model.get_image_features(None, None, return_dict=True)
        self.assertEqual(tuple(inputs.cached_loss(model, None, None, rows, prepared).pooler_output.shape),
                         (3, 1024))
        self.assertNotIn("get_image_features", vars(inner))
        inputs.loss = lambda *_: None
        with self.assertRaisesRegex(ValueError, "unused"):
            inputs.cached_loss(model, None, None, rows, prepared)
        self.assertNotIn("get_image_features", vars(inner))


if __name__ == "__main__":
    unittest.main()
