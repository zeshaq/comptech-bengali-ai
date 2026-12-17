"""Exercise the frozen gate/CTC alignment without using any lab images."""
from contextlib import ExitStack
from importlib.util import find_spec
from unittest.mock import patch
import unittest

if find_spec("torch") and find_spec("safetensors"):
    import route_read as r
    import numpy as np
    import torch
else:
    r = None


@unittest.skipUnless(r, "Requires PyTorch and Safetensors")
class Measurement(unittest.TestCase):
    def test_staggered_last_batch(self):
        class Gate:
            def __call__(self, x):
                return 255*x[:, 0, 0, 0]-128

        def recognizer(x):
            n = len(x)
            logits = torch.zeros(n, r.h.STEPS, 11)
            logits[:, :, 0] = 10
            logits[:, 11, 1] = 30
            return logits

        with ExitStack() as stack:
            stack.enter_context(patch.object(torch.Tensor, "cuda", lambda self: self))
            for key in ("synchronize", "reset_peak_memory_stats"):
                stack.enter_context(patch.object(torch.cuda, key, lambda: None))
            images = np.zeros((129, 48, 288), dtype=np.uint8)
            images[1::2] = 255
            ids = [str(i) for i in range(129)]
            rows, _, times = r.measure(recognizer, Gate(), ids, images)
            self.assertEqual(len(times), 2)
            self.assertEqual([x["id"] for x in rows], ids)
            self.assertTrue(all(row["hyp"] == "০" and 0.9 < row["ctc"] < 1 for row in rows))
            self.assertEqual([row["gate"] > .5 for row in rows], [i%2 == 0 for i in range(129)])
            with self.assertRaises(ValueError):
                r.measure(recognizer, Gate(), ids[:-1], images)
