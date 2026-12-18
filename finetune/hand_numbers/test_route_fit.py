"""Synthetic checks for the matched field routing design."""
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if find_spec("torch") and find_spec("safetensors"):
    import route_fit as r
    import torch
else:
    r = None


@unittest.skipUnless(r, "Requires the lab PyTorch environment")
class Paired(unittest.TestCase):
    def test_index_and_order(self):
        lengths = torch.tensor([1, 0, 4, 0, 2])
        good = sha256(torch.tensor([0, 2, 4]).numpy().astype("<u4").tobytes()).hexdigest()
        with patch.multiple(r, PAIRS=3, BLANKS=2, INDICES=good):
            a, b = r.indices(lengths)
            self.assertEqual(a.tolist(), [0, 2, 4])
            self.assertEqual(b.tolist(), [1, 3])
            with self.assertRaises(ValueError):
                r.indices(lengths.flip(0).roll(1))

    def test_shuffle(self):
        def sample(seed):
            stream = sha256()
            order, scales = r.plan(torch.Generator().manual_seed(seed), stream)
            self.assertEqual(order.shape, (562, 240))
            self.assertEqual(scales.shape, order.shape)
            self.assertTrue(torch.equal(order.flatten().sort().values, torch.arange(r.N)))
            self.assertTrue(torch.equal(order[:, :r.P]+r.PAIRS, order[:, r.P:2*r.P]))
            self.assertGreaterEqual(order[:, 2*r.P:].min().item(), 2*r.PAIRS)
            self.assertTrue(torch.equal(scales[:, :r.P], scales[:, r.P:2*r.P]))
            return stream.hexdigest()
        self.assertEqual(sample(4), sample(4))
        self.assertNotEqual(sample(4), sample(5))

    def test_architecture(self):
        model = r.Router()
        x = r.h.ink_tensor(torch.randint(0, 256, (6, 48, 288), dtype=torch.uint8))
        logits = model(x)
        self.assertEqual(logits.shape, (6,))
        self.assertTrue(torch.isfinite(logits).all().item())
        r.F.binary_cross_entropy_with_logits(logits, torch.tensor([1., 1., 0., 0., 0., 0.])).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        with self.assertRaises(ValueError):
            model(x[:, :, :, :-2])

    def test_stage(self):
        self.assertEqual(r.STEPS, 6744)
        self.assertAlmostEqual(r.lr(r.WARM), .0015)
        self.assertAlmostEqual(r.lr(r.STEPS), .0015*.05)
        self.assertEqual(len(r.scripts()), 3)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/"hashes.json").write_text("{}")
            with self.assertRaises(ValueError):
                r.negatives(Path(tmp), "distinct")
