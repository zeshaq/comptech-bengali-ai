from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch") and find_spec("safetensors"), "Needs lab Torch")
class BlindRead(unittest.TestCase):
    def test_empty_lines_and_segments(self):
        import numpy as np
        from types import SimpleNamespace
        import torch
        from ink import Line
        from read_scratch import predict
        ink = np.full((48, 160), 240, np.uint8)
        blank = Line.observe(ink.copy())
        ink[10:33, 12:28] = 20
        ink[13:38, 50:90] = 28
        line = Line.observe(ink)

        def forward(batch):
            self.assertEqual(tuple(batch.shape), (2, 1, 32, 256))
            output = torch.zeros(2, 64, 3)
            output[:, :, 0] = 8.
            output[0, 2, 1] = 19.
            output[0, 4, 1] = 19.
            return output

        fake = SimpleNamespace(training=False, cuts=lambda x, w: w, reader=forward, alphabet="৭7")
        self.assertEqual(predict(fake, [blank], "cpu"), [[]])
        empty, words = predict(fake, [blank, line], "cpu")
        self.assertFalse(empty)
        self.assertEqual([w["text"] for w in words], ["৭৭", ""])
        self.assertEqual([w["box"] for w in words], [[12, 10, 28, 33], [50, 13, 90, 38]])
        self.assertTrue(all(0 < w["score"] < 1 for w in words))
        fake.training = True
        with self.assertRaises(ValueError):
            predict(fake, [line], "cpu")

    def test_does_not_silently_lose_cuts(self):
        import numpy as np
        from types import SimpleNamespace
        import torch
        from ink import Line
        from read_scratch import predict
        ink = np.full((48, 160), 220, np.uint8)
        ink[:30, 10:30] = 48
        ink[10:24, 110:140] = 20
        fake = SimpleNamespace(training=False, cuts=lambda x, w: torch.zeros(0))
        with self.assertRaises(ValueError):
            predict(fake, [Line.observe(ink)], "cpu")
