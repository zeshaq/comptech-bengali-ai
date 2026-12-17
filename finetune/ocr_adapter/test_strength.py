"""Synthetic controls. Never opens a real adapter or requires a CUDA device."""
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import strength as s


class Contract(unittest.TestCase):
    def test_only_fixed_grid_and_sources(self):
        self.assertEqual(list(s.QUARTERS), [0, 1, 2, 3, 4])
        for q in s.QUARTERS:
            plan = s.plan("paper", q)
            self.assertEqual(plan["fp32_multiplier"], .5 * q)
            self.assertEqual(plan["merged_projections"], 72 if q else 0)
        for split, q in (("test", 2), ("bn", 5), ("bn", -1), ("bn", True), ("bn", .5)):
            with self.assertRaises(ValueError):
                s.plan(split, q)
        with patch.object(s, "ADAPTER_CODE", "1" * 64), self.assertRaises(ValueError):
            s.plan("print", 0)

    def test_unreviewed_training_and_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "training.json").write_text("{}")
            (folder / "adapter.safetensors").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "original training"):
                s.verify_adapter(folder)


@unittest.skipUnless(find_spec("torch") and find_spec("safetensors"), "needs the lab CPU environment")
class Weights(unittest.TestCase):
    def setUp(self):
        import adapter
        import torch
        from torch import nn

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.torch, self.adapter = torch, adapter
        torch.manual_seed(4)
        parent = nn.Module()
        parent.model = nn.Module()
        parent.model.visual = nn.Linear(8, 8)
        decoder = parent.model.language_model = nn.Module()
        decoder.layers = nn.ModuleList(nn.Module() for _ in range(18))
        for layer in decoder.layers:
            layer.self_attn = nn.Module()
            for name in adapter.PROJECTIONS:
                setattr(layer.self_attn, name, nn.Linear(8, 7, bias=False))
        self.parent = parent.bfloat16().eval()
        self.params = adapter.attach(deepcopy(self.parent))
        with torch.no_grad():
            for p in self.params.values():
                p.uniform_(-.12, .12)
        self.issue()

    def issue(self, revision=s.PARENT.revision):
        weights = self.folder / "adapter.safetensors"
        self.adapter.save(self.params, weights, revision)
        stamp = s.digest(weights)
        meta = dict(base_revision=s.PARENT.revision, repository=s.PARENT.repo, adapter_sha256=stamp,
                    gpu_uuid="fixture", rank=16)
        path = self.folder / "training.json"
        path.write_text(json.dumps(meta))
        self.enterContext(patch.multiple(s, TRAINING=s.digest(path), ADAPTER=stamp,
                                         DEVICE=sha256(b"fixture").hexdigest()))

    def test_endpoints_and_exact_fp32_round_once(self):
        before = {p.name: s.digest(p) for p in self.folder.iterdir()}
        base = self.parent.state_dict()
        standard = deepcopy(self.parent)
        self.adapter.merge(standard, self.folder, s.PARENT.revision)
        full = standard.state_dict()
        hashes = set()
        for q in s.QUARTERS:
            actual = deepcopy(self.parent)
            receipt = s.merge(actual, self.folder, "bps", q)
            hashes.add(receipt["merged_sha256"])
            state = actual.state_dict()
            self.assertEqual(state.keys(), base.keys())
            double_rounding_differs = False
            for k, w in state.items():
                if q == 0 or k.startswith("model.visual."):
                    target = base[k]
                elif q == 4:
                    target = full[k]
                else:
                    prefix = k.removesuffix("weight")
                    delta = self.params[prefix + "up"] @ self.params[prefix + "down"]
                    target = (base[k].float() + 2 * delta * (q / 4)).bfloat16()
                    rounded = (base[k].float() + (full[k].float() - base[k].float()) * (q / 4)).bfloat16()
                    double_rounding_differs |= not self.torch.equal(target, rounded)
                self.assertTrue(self.torch.equal(w, target))
            if 0 < q < 4:
                self.assertTrue(double_rounding_differs)
            if q:
                with self.assertRaisesRegex(ValueError, "fresh"):
                    s.merge(actual, self.folder, "bn", q)
        self.assertEqual(len(hashes), 5)
        self.assertEqual(before, {p.name: s.digest(p) for p in self.folder.iterdir()})

    def test_bad_metadata_tensor_dtype_and_repeat(self):
        self.issue("other")
        with self.assertRaisesRegex(ValueError, "metadata"):
            s.merge(deepcopy(self.parent), self.folder, "paper", 1)
        self.issue()
        with self.assertRaisesRegex(ValueError, "bare BF16"):
            s.merge(deepcopy(self.parent).float(), self.folder, "paper", 1)
        key = next(iter(self.params))
        for bad in (self.params[key].half(), self.torch.full_like(self.params[key], float("inf"))):
            self.params[key] = bad
            self.issue()
            with self.assertRaisesRegex(ValueError, "invalid adapter"):
                s.merge(deepcopy(self.parent), self.folder, "bn", 2)


if __name__ == "__main__":
    unittest.main()
