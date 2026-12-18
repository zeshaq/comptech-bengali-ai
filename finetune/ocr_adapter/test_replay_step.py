"""Check in-memory optimizer restoration without a GPU or private inputs."""
from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import replay_step as probe


class ReplayTest(unittest.TestCase):
    def test_learning_rate(self):
        self.assertAlmostEqual(probe.rate(1937), .0001, places=12)
        self.assertGreater(probe.rate(1936), probe.rate(1937))
        self.assertEqual(probe.rate(3874), 0)

    @unittest.skipUnless(find_spec("torch"), "Requires lab Torch")
    def test_restore_all_parameters_moments_steps_and_rng(self):
        import torch

        weight = torch.nn.Parameter(torch.tensor([[1., -3.], [5., -.75]]))
        params = {"weight": weight}
        opt = torch.optim.AdamW(params.values(), lr=.01)
        weight.square().sum().backward()
        opt.step()
        first = probe.state(torch, params, opt)
        cuda = SimpleNamespace(get_rng_state=torch.get_rng_state, set_rng_state=torch.set_rng_state)
        with patch.object(torch.cuda, "get_rng_state", cuda.get_rng_state), \
                patch.object(torch.cuda, "set_rng_state", cuda.set_rng_state):
            snap = probe.capture(torch, params, opt)
            expected = torch.rand(3)
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                weight.sum().backward()
                opt.step()
                self.assertNotEqual(probe.state(torch, params, opt), first)
                probe.restore(torch, params, opt, snap)
                self.assertEqual(probe.state(torch, params, opt), first)
                self.assertTrue(torch.equal(expected, torch.rand(3)))
                self.assertIsNone(weight.grad)


if __name__ == "__main__":
    unittest.main()
