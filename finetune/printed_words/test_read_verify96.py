"""Invented blind fields under a frozen pair. Do not load a real checkpoint or image."""
from importlib.util import find_spec
import unittest
from unittest.mock import patch

if find_spec("torch") and find_spec("safetensors"):
    import torch
    import read_verify96 as observer
else:
    observer = None


@unittest.skipIf(observer is None, "Requires CPU lab dependencies")
class Blind(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        observer.cpu.isolate()
        observer.cpu.configure()

    def test_repeat(self):
        models = [observer.train.initial(s).eval().requires_grad_(False) for s in observer.net.SEEDS]
        before = [observer.train.state(m, 0) for m in models]
        items = [dict(id=str(i)) for i in range(128)]
        images = torch.randint(256, (128, 80, 512), dtype=torch.uint8)
        with patch.dict(observer.data.COUNT, dev=128):
            a, times = observer.observe(items, images, models)
            b, _ = observer.observe(items, images, models)
            self.assertEqual(a, b)
            self.assertEqual([r["id"] for r in a], [str(i) for i in range(128)])
            self.assertEqual(len(times), 2)
            self.assertEqual(before, [observer.train.state(m, 0) for m in models])
            with self.assertRaises(ValueError):
                observer.observe(items[:-1], images[:-1], models)
            models[1].train()
            with self.assertRaises(ValueError):
                observer.observe(items, images, models)

    def test_fixed_strings(self):
        class Stub(torch.nn.Module):
            def __init__(self, shift):
                super().__init__()
                self.shift = shift

            def forward(self, x):
                scores = torch.zeros(len(x), 128, 24)
                scores[:, 0, 1] = 1.
                scores[2, 0, 1+self.shift] = 2.
                scores[3, 0, 1] = 0.
                logits = torch.ones(len(x))
                logits[1] = self.shift-1.
                return scores, logits

        models = [Stub(i).eval() for i in (0, 1)]
        with torch.inference_mode():
            rows = list(observer.readings([dict(id=i) for i in range(64)], torch.zeros(64), models))
        self.assertEqual([r["reason"] for r in rows[:4]], [None, "unsupported", "disagree", "empty"])
        self.assertEqual(rows[0]["offer"], "0")
        self.assertEqual(rows[1]["texts"], ["0", "0"])
        self.assertEqual(rows[2]["texts"], ["0", "1"])
        self.assertEqual(rows[3]["logits"], [1., 1.])


if __name__ == "__main__":
    unittest.main()
