from importlib.util import find_spec
import unittest

if find_spec("torch") and find_spec("safetensors"):
    import torch
    import fit_line as fit
    import line_crnn as line


@unittest.skipUnless(find_spec("torch") and find_spec("safetensors"), "Training environment only")
class TestLine(unittest.TestCase):
    def test_widths_and_gradients(self):
        model = line.LineReader().to(memory_format=torch.channels_last)
        images = torch.randint(0, 256, (2, 48, 96), dtype=torch.uint8)
        table = torch.rand((2, 6))
        x = line.augment(line.transform(images), table)
        self.assertEqual(x.shape, (2, 1, 48, 96))
        self.assertTrue((x >= 0).all() and (x <= 1).all())
        logits = model(x)
        self.assertEqual(logits.shape, (2, 24, 165))
        y = torch.tensor([[162, 1, 1], [21, 5, 0]])
        n = torch.tensor([3, 2])
        loss = line.loss(logits, y, n)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        with self.assertRaises(ValueError):
            model(x[:, :, :, :95])

    def test_valid_sequence(self):
        self.assertEqual(line.greedy([0, 1, 1, 0, 1, 164, 0]), [1, 1, 164])
        self.assertEqual(line.greedy([0]), [])
        y = torch.tensor([[1, 1, 1], [161, 0, 0]])
        n = torch.tensor([3, 1])
        line.validate_targets(y, n, 20, 161)
        with self.assertRaises(ValueError):
            line.validate_targets(y, n, 16, 161)
        with self.assertRaises(ValueError):
            line.validate_targets(y, n, 20, 160)
        with self.assertRaises(ValueError):
            line.validate_targets(y, n+1, 24, 161)
        self.assertEqual(fit.recode(y, n).shape, y.shape)

    def test_no_unseen_rows_or_oversampling(self):
        def run(seed):
            return [(width, ids.tolist()) for width, ids in fit.batches(
                torch.Generator().manual_seed(seed), line.FIT)]
        plan = run(1217)
        self.assertEqual(plan, run(1217))
        self.assertNotEqual(run(1218), plan)
        self.assertEqual(len(plan), 179)
        for w, n in line.FIT.items():
            bins = [idx for j, idx in plan if j == w]
            self.assertEqual(sorted(i for row in bins for i in row), list(range(n)))
            self.assertLessEqual(max(map(len, bins)), 64)
            self.assertLessEqual(max(map(len, bins))-min(map(len, bins)), 1)
        self.assertEqual(fit.rate(3*179), fit.RATE)
        self.assertAlmostEqual(fit.rate(fit.STEPS), .025*fit.RATE)

    def test_no_op(self):
        x = line.transform(torch.full((2, 48, 128), 255, dtype=torch.uint8))
        params = torch.ones((2, 6)) * .5
        self.assertTrue(torch.equal(line.augment(x, params), x))
        self.assertEqual(float(x.max()), 0.)
        with self.assertRaises(ValueError):
            line.augment(x, params[:1])


if __name__ == "__main__":
    unittest.main()
