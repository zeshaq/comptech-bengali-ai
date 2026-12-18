"""Small invented whole-field inputs, CTC examples and a four-step model round trip."""
import contextlib
import io
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import verify96_data as data

try:
    import torch
    import safetensors
except ImportError:
    torch = None
else:
    import train_verify96 as train
    import verify96 as net


class Data(unittest.TestCase):
    def test_targets(self):
        for spelling, view in (("০১2৩৪৫৬", "digits"), ("৳০১,2৩৪.৫৬", "amount")):
            labels, n = data.target(dict(kind="single", words=[dict(text=spelling)], view=view))
            self.assertEqual(n, len(spelling))
            self.assertEqual("".join(data.ALPHABET[i-1] for i in labels[:n]), spelling)
            self.assertFalse(labels[n:].any())
            with self.assertRaises(ValueError):
                data.target(dict(kind="single", words=[dict(text=spelling)],
                                 view="digits" if view == "amount" else "amount"))
        for k in ("blank", "code", "en", "bn", "pair"):
            row, n = data.target(dict(view=k))
            self.assertFalse(row.any() or n)
        with self.assertRaises(ValueError):
            data.target(dict(view="unexpected"))

    def test_full_rectangle_and_even_ties(self):
        pixels = np.full((80, 512), 255, np.uint8)
        self.assertFalse(data.normalize(pixels).any())
        for spread in (1, 8, 16, 18, 34, 60, 128, 255):
            pixels[0, 0:256] = np.arange(256, dtype=np.uint8).clip(255-spread, 255)
            expected = np.rint((255-pixels).astype(float)*255/max(16, spread))
            np.testing.assert_array_equal(expected, data.normalize(pixels))
        with self.assertRaises(ValueError):
            data.normalize(pixels[:, 1:])


@unittest.skipIf(torch is None, "Requires the CPU lab dependencies")
class Model(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        train.cpu.isolate()
        train.cpu.configure()

    def test_initial_states_and_orders(self):
        for seed, start, order in [
            (9601, "09eedd1b26758defd29d46499e2b73bfff742b86a2f35b40d6be3955d869376b",
             "271cdb061236a2088ed33a00420d4edae92dc1bde64758b03bd64caf0692dd07"),
            (9602, "a9e4b5e07aae55fd8dbbc3e24f5ff6abe8e1ec321b5b7a5dfd61c7e8c0300524",
             "f1d2ac2aa6fbffff705b12629c0fceff06d3d732ca070da1c6e0a89940028c96")]:
            model = train.initial(seed)
            self.assertEqual(model.head.bias[0].item(), 2.)
            self.assertEqual(train.state(model, 0), start)
            for params, indices in train.schedule(seed):
                self.assertEqual(indices.shape, (480, 64))
                self.assertTrue(torch.equal(indices.flatten().sort().values, torch.arange(30720)))
            self.assertEqual(params["cumulative"], order)
            self.assertEqual(params["steps"], 9600)
        self.assertEqual(net.rate(480), .002)
        self.assertEqual(net.rate(9600), .0001)
        with self.assertRaises(ValueError):
            net.rate(0)

    def test_decode(self):
        scores = torch.zeros(1, 128, 24)
        for j, token in enumerate((1, 1, 0, 1, 11, 21, 22, 23)):
            scores[0, j, token] = 1.
        self.assertEqual(net.decode(scores), ["00০.,৳"])
        scores[0, 0, 2] = math.nan
        with self.assertRaises(ValueError):
            net.decode(scores)

    def test_no_language_rule(self):
        self.assertEqual(net.offer([".৳"]*2, [1e-20, 3.]), (".৳", None))
        self.assertEqual(net.offer(["0", "০"], [1., 1.]), (None, "disagree"))
        self.assertEqual(net.offer(["", ""], [1., 1.]), (None, "empty"))
        self.assertEqual(net.offer(["0", ""], [0., 1.]), (None, "unsupported"))
        with self.assertRaises(ValueError):
            net.offer(["0", "0"], [math.nan, 1.])

    def test_mask_and_normalization(self):
        tokens = torch.zeros((3, 128, 24), requires_grad=True)
        judge = torch.zeros(3, requires_grad=True)
        targets = torch.zeros((3, 24), dtype=torch.long)
        sizes = torch.tensor([2, 1, 0])
        targets[0, :2] = 1
        targets[1, :1] = 19
        total, ctc, bce = net.loss(tokens, judge, targets, sizes)
        # A repeated pair needs at least one intervening blank.
        expected = ((128*math.log(24)-math.log(math.comb(129, 4)))/2+
                    (128*math.log(24)-math.log(math.comb(129, 2))))/2
        self.assertAlmostEqual(ctc.item(), expected, delta=.001)
        self.assertAlmostEqual(bce.item(), math.log(2), places=6)
        total.backward()
        self.assertFalse(tokens.grad[-1].any())
        self.assertTrue((judge.grad.sign() == torch.tensor([-1, -1, 1])).all())
        with self.assertRaises(ValueError):
            net.loss(tokens, judge, targets, sizes*0)
        total, ctc, _ = net.loss(tokens, judge, targets*0, sizes*0)
        self.assertEqual(ctc.item(), 0.)
        self.assertAlmostEqual(total.item(), .5*math.log(2))

    def test_fit_load_and_reject_changes(self):
        rng = np.random.default_rng(7)
        x = rng.integers(256, size=(8, 80, 512), dtype=np.uint8)
        t = np.zeros((8, 24), dtype=np.uint8)
        t[:6, :8] = rng.integers(1, 24, size=(6, 8), dtype=np.uint8)
        sizes = (t > 0).sum(1).astype(np.uint8)
        with (TemporaryDirectory() as temp, patch.multiple(net, COUNT=8, BATCH=4, WARMUP=2, STEPS=4, EPOCHS=2),
              patch.dict(data.COUNT, train=8), patch.object(data, "arrays", return_value=({}, (x, t, sizes))),
              contextlib.redirect_stdout(io.StringIO())):
            root = Path(temp)
            trainpin = "a"*64
            old = os.umask(0o077)
            self.addCleanup(os.umask, old)
            pins = [train.fit(root/"train", trainpin, s, root/str(s)) for s in net.SEEDS]
            with self.assertRaises(ValueError):
                train.seal(root, trainpin, pins[::-1])
            pin = train.seal(root, trainpin, pins)
            models, _ = train.load(root, pin)
            for model in models:
                self.assertFalse(model.training or any(p.requires_grad for p in model.parameters()))
                self.assertEqual(model(torch.from_numpy(x))[0].shape, (8, 128, 24))
            (root/"9601"/train.WEIGHTS).write_bytes(b"bad")
            with self.assertRaises(ValueError):
                train.load(root, pin)


if __name__ == "__main__":
    unittest.main()
