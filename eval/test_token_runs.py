"""Trace tests on invented distributions only."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

from token_runs import join, probe, RUNNER


class ProbabilityTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(id="before", image_sha256="same", tokens=2, truncated=False, prompt_tokens=12,
                        raw_hyp="১২", hyp="১২", engine="engine", revision="rev")
        self.new = dict(self.row, id="after")
        self.prob = dict(id="after", token_probs=[.96, .8], first_eos=.03)

    def test_pinned_script_and_parity(self):
        self.assertEqual(probe.digest(probe.__file__), RUNNER)
        self.assertEqual(join(self.row, self.new, self.prob)["id"], "before")
        for change in (dict(id="other"), dict(image_sha256="new"), dict(raw_hyp="১২ "),
                       dict(prompt_tokens=3), dict(hyp="12"), dict(truncated=True), dict(tokens=3)):
            with self.assertRaises(ValueError):
                join(self.row, dict(self.new, **change), self.prob)

    def test_bad_probabilities(self):
        for delta in (dict(first_eos=.05), dict(first_eos=float("nan")), dict(token_probs=[.96]),
                      dict(token_probs=[1., 1.1]), dict(token_probs=[True, .98]),
                      dict(token_probs=[.96, float("nan")]), dict(first_eos=0), dict(extra=1)):
            with self.assertRaises(ValueError):
                join(self.row, self.new, dict(self.prob, **delta))
        with self.assertRaises(ValueError):
            join(dict(self.row, tokens=1), dict(self.new, tokens=1), dict(self.prob, token_probs=[.96]))

    @unittest.skipUnless(find_spec("torch"), "Requires lab Torch")
    def test_traces_pad_and_cap(self):
        import torch

        scores = [torch.tensor([[1., 2., 3.], [0., 4., 1.]]), torch.tensor([[1., 2., 3.], [0., 1., 4.]])]
        ids = torch.tensor([[2, 0], [1, 2]])
        a, b = probe.trace(ids, scores, torch)
        self.assertEqual(a["token_probs"], [a["first_eos"]])
        self.assertEqual(len(b["token_probs"]), 2)
        self.assertAlmostEqual(b["first_eos"], 0.04661262, places=6)
        self.assertGreater(min(b["token_probs"]), .90)
        for bad in ([[2, 1], [1, 2]], [[2, 0], [1, 0]], [[2, 0], [2, 0]]):
            with self.assertRaises(ValueError):
                probe.trace(torch.tensor(bad), scores, torch)
        capped = torch.tensor([[1] * 256])
        p = probe.trace(capped, [scores[0][1:]] * 256, torch)
        self.assertEqual(len(p[0]["token_probs"]), 256)
        with self.assertRaises(ValueError):
            probe.trace(capped[:, :-1], [scores[0][1:]] * 255, torch)
        with self.assertRaises(ValueError):
            probe.trace(torch.tensor([[1] * 256 + [2]]), [scores[0][1:]] * 256 + [scores[1][1:]], torch)

    @unittest.skipUnless(find_spec("torch"), "Requires lab Torch")
    def test_warmup_excluded_and_prefix_preserved(self):
        import torch

        def generate(**kwargs):
            return NS(sequences=torch.tensor([[80, 2]]), scores=(torch.tensor([[1., 2., 3.]]),))

        model = NS(generate=generate)
        rows = [dict(id="first"), dict(id="last")]
        with TemporaryDirectory() as temp:
            path = Path(temp) / "token_stats.jsonl"
            info = probe.attach(model, rows, path.parent, torch)
            for i in range(3):
                result = model.generate(input_ids=torch.tensor([[80]]))
                self.assertEqual(result.tolist(), [[80, 2]])
                self.assertEqual(path.exists(), i > 0)
            self.assertEqual(info["images"], 2)
            self.assertEqual(info["sha256"], probe.digest(path))
            self.assertEqual(len(path.read_text().splitlines()), 2)
            with self.assertRaises(ValueError):
                model.generate(input_ids=torch.tensor([[81]]))


if __name__ == "__main__":
    unittest.main()
