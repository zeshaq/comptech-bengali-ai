from importlib.util import find_spec
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import cut_training_data as data


class TestCutData(unittest.TestCase):
    def test_every_column_and_internal_gap_survives(self):
        rng = random.Random(6)
        for _ in range(75):
            x = np.full((35, 240), 245, np.uint8)
            for a in (5, 16, 46, 57, 77, 137, 148, 210):
                x[rng.randint(2, 9):rng.randint(20, 32), a:a+8] = rng.randint(1, 85)
            line = data.Line.observe(x)
            flags = [False, True, False, False, True, False, True]
            narrow = data.shorten(line, flags, rng)
            self.assertLess(narrow.pixels.shape[1], line.pixels.shape[1])
            self.assertEqual(len(narrow.gaps), len(line.gaps))
            for (a, b), (c, d), target in zip(line.gaps, narrow.gaps, flags, strict=True):
                self.assertTrue(1 <= d-c <= b-a)
                self.assertTrue(target or b-a == d-c)
            crops = lambda r: [r.pixels[y:v, x:u].tobytes() for x, y, u, v in r.regions(flags)]
            self.assertEqual(crops(line), crops(narrow))

    def test_blank_and_single_word(self):
        x = np.full((40, 100), 250, np.uint8)
        for strip in (slice(0), slice(5, 25), slice(35, 51)):
            x[8:32, strip] = 36
            sample = data.Line.observe(x)
            self.assertIs(data.shorten(sample, [False]*len(sample.gaps), random.Random(5)), sample)
            with self.assertRaises(ValueError):
                data.shorten(sample, [True, True], random.Random(5))

    def test_missing_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "info.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "Unreviewed"):
                data.load(root, "0" * 64)

    @unittest.skipUnless(all(find_spec(n) for n in ("torch", "safetensors")), "Lab Torch required")
    def test_replay_alignment(self):
        import train_cuts as trainer
        x = trainer.torch.arange(32)[trainer.torch.randperm(32)]
        left, right = [trainer.choose(x, name, 16) for name in trainer.ARMS]
        self.assertEqual(left.tolist(), (right % 16).tolist())
        self.assertEqual(sorted(left.tolist()), sorted(list(range(16)) * 2))
        self.assertEqual(sorted(right.tolist()), list(range(32)))
        self.assertTrue(0 < trainer.rate(1, 5000) < trainer.rate(200, 5000))
        self.assertAlmostEqual(trainer.rate(5000, 5000), .00004)
        with self.assertRaisesRegex(ValueError, "Unrecognized"):
            trainer.choose(x, "other", 16)

    @unittest.skipUnless(all(find_spec(n) for n in ("torch", "safetensors")), "Lab Torch required")
    def test_fixed_pool_vjp(self):
        import train_cuts as trainer
        torch = trainer.torch
        for dtype in (torch.bfloat16, torch.float32, torch.float64):
            a = torch.randn(3, 64, 2, 4, dtype=dtype).contiguous(memory_format=torch.channels_last)
            a.requires_grad_()
            ref = torch.nn.AdaptiveAvgPool2d((1, 2))(a)
            out = trainer.NonoverlapPool()(a)
            self.assertTrue(torch.equal(ref, out))
            g = torch.randn_like(ref)
            true, = torch.autograd.grad(ref, a, grad_outputs=g)
            actual, = torch.autograd.grad(out, a, grad_outputs=g)
            self.assertTrue(torch.equal(true, actual))
        with self.assertRaisesRegex(ValueError, "windows"):
            trainer.NonoverlapPool()(torch.zeros(3, 64, 2, 5))
