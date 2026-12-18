from hashlib import sha256
from importlib.util import find_spec
import itertools
import unittest

if find_spec("torch") and find_spec("safetensors"):
    import torch
    import hand_ctc as h
    import fit_hand as fit


@unittest.skipUnless(find_spec("torch") and find_spec("safetensors"), "Requires training runtime")
class CTC(unittest.TestCase):
    def test_ctc_blank_and_repetition(self):
        self.assertEqual(h.collapse([0, 1, 1, 0, 1, 10, 0]), [1, 1, 10])
        self.assertEqual(h.collapse([0] * 72), [])
        path = [1, 0] * 5 + [1] + [0]*61
        logits = torch.full((2, h.STEPS, 11), -30.)
        logits[0, :, 0] = 30
        logits[1, torch.arange(h.STEPS), path] = 30
        self.assertEqual(h.predictions(logits), [("", 1.), ("০"*6, 1.)])

    def test_exact_sum(self):
        scores = torch.tensor([[.4, .6, 0.], [.2, .5, .3], [.5, .35, .15]])
        logits = torch.full((1, 3, 11), -100.)
        logits[0, :, :3] = scores.clamp_min(1e-30).log()
        target, p = h.predictions(logits)[0]
        wanted = sum(float(scores[0, a] * scores[1, b] * scores[2, c])
                     for a, b, c in itertools.product(range(3), repeat=3) if h.collapse([a, b, c]) == [1])
        self.assertEqual(target, "০")
        self.assertAlmostEqual(p, wanted, places=6)
        self.assertGreater(p, .6*.5*.5)

    def test_network_path_and_gradients(self):
        model = fit.start(1217).to(memory_format=torch.channels_last)
        x = torch.randint(0, 256, (3, 48, 288), dtype=torch.uint8)
        x[0] = 255
        ink = fit.shrink(h.ink_tensor(x), torch.tensor([1., .8, .4]))
        self.assertEqual(float(ink[0].abs().sum()), 0.)
        logits = model(ink)
        self.assertEqual(logits.shape, (3, 72, 11))
        labels = torch.tensor([[0]*6, [1]*6, [10, 0, 0, 0, 0, 0]])
        lengths = torch.tensor([0, 6, 1])
        loss = h.losses(logits, labels, lengths)
        self.assertTrue(torch.isfinite(loss).all())
        loss.sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        with self.assertRaises(ValueError):
            model(ink[:, :, :-1])

    def test_common_initialization(self):
        def fingerprint(seed):
            return sha256(fit.save(fit.start(seed).state_dict())).hexdigest()
        self.assertEqual(fingerprint(1217), fingerprint(1217))
        self.assertNotEqual(fingerprint(1218), fingerprint(1219))

    def test_schedule(self):
        self.assertEqual(fit.STEPS, 4496)
        self.assertEqual(fit.N % fit.BATCH, 0)
        self.assertEqual(fit.lr(fit.WARM), fit.LR)
        self.assertAlmostEqual(fit.lr(fit.STEPS), .05 * fit.LR)
        self.assertTrue(all(0. < fit.lr(i) <= fit.LR for i in range(1, fit.STEPS+1)))

    def test_invalid_likelihood(self):
        with self.assertRaises(ValueError):
            h.predictions(torch.full((2, 3, 11), float("nan")))


if __name__ == "__main__":
    unittest.main()
