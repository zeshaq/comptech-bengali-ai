from importlib.util import find_spec
import unittest

if find_spec("torch") and find_spec("safetensors"):
    import torch
    import train_retention as tr


@unittest.skipUnless(find_spec("torch") and find_spec("safetensors"), "Training environment only")
class Retention(unittest.TestCase):
    def test_lexical_intervention(self):
        y = torch.tensor([[1, 2], [2, 2], [2, 0], [2, 0], [3, 3], [1, 4]], dtype=torch.int32)
        w, mask, n = tr.weights(y, "Zক৮9", 2, 4)
        self.assertEqual(n, 1)
        self.assertEqual(mask.tolist(), [True, True, True, True, False, False])
        self.assertEqual(float(w[0]/w[1]), 4.)
        self.assertEqual(float(w[0]/w[-1]), 4.)
        self.assertAlmostEqual(float(w.mean()), 1., places=6)
        self.assertTrue((tr.weights(y, "Zক৮9", 2, 1)[0] == 1).all())
        with self.assertRaises(ValueError):
            tr.weights(y.flip(0), "Zক৮9", 2, 4)

    def test_kl_direction_and_mask(self):
        x = torch.tensor([[[3., 0.], [0., 3.]], [[-1., 1.], [1., -1.]]], requires_grad=True)
        y = torch.zeros_like(x)
        lengths = torch.tensor([1, 2])
        mask = torch.tensor([True, False])
        loss = tr.divergence(x, y, lengths, mask)
        logq = (x[0, 0]/2).log_softmax(-1)
        expected = 2*(torch.tensor(.5).log()-logq.mean())
        self.assertAlmostEqual(float(loss.detach()), float(expected.detach()), places=6)
        loss.backward()
        self.assertTrue((x.grad[0, 0] != 0).all())
        self.assertTrue((x.grad[0, 1] == 0).all())
        self.assertTrue((x.grad[1] == 0).all())
        self.assertAlmostEqual(float(tr.divergence(y, y, lengths, mask)), 0.)
        with self.assertRaises(ValueError):
            tr.divergence(y, x, lengths, mask)


if __name__ == "__main__":
    unittest.main()
