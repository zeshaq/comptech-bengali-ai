from importlib.util import find_spec
import unittest

import repeat_backward as probe


@unittest.skipUnless(find_spec("torch"), "Requires lab Torch")
class RetainedTest(unittest.TestCase):
    def test_repeated_gradient_preserves_graph_and_no_accumulation(self):
        import torch
        x = torch.tensor([[2., -1.]], requires_grad=True)
        y = x.square()
        report, first = probe.repeat(torch, y, {"x": x}, 3, torch.ones_like(y))
        self.assertEqual(report["same_as_first"], 3)
        self.assertFalse(report["changed"])
        self.assertTrue(torch.equal(first["x"], 2 * x))
        self.assertIsNone(x.grad)
        self.assertIn("AccumulateGrad", probe.operations(y))
        with self.assertRaises(ValueError):
            probe.repeat(torch, y, {"x": x}, 1)

    def test_varying_gradient_is_detected(self):
        import torch
        x = torch.tensor([1., 2.], requires_grad=True)
        offsets = iter((0, 1, 0, -3))
        x.register_hook(lambda g: g + next(offsets))
        report, _ = probe.repeat(torch, x.sum(), {"p": x}, 4)
        self.assertEqual(report["distinct"], 3)
        self.assertEqual(report["changed"]["p"], dict(runs=2, max_count=2, max_abs=3.))

    def test_isolate(self):
        import torch
        qkv = tuple(torch.randn(1, 1, 6, 4, requires_grad=True) for _ in range(3))
        out = torch.nn.functional.scaled_dot_product_attention(*qkv)
        result = probe.one_graph(torch, out.sum(), dict(zip("qkv", qkv)), dict(args=qkv, kw={}, out=out))
        self.assertEqual(result["attention"]["distinct"], 1)
        self.assertEqual(result["distinct"], 1)
