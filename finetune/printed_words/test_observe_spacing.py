from importlib.util import find_spec
import unittest

READY = all(find_spec(k) for k in ("torch", "safetensors", "numpy", "PIL"))


@unittest.skipUnless(READY, "CPU Torch runtime needed")
class ObserverTest(unittest.TestCase):
    def setUp(self):
        global sp, torch
        import observe_spacing as sp
        import torch
        torch.manual_seed(1217)

    def test_join_across_encoder_chunks_and_empty_line(self):
        data = torch.arange(1040, dtype=torch.float32)[:, None]
        sizes = [31]*33 + [0, 17, 0]

        def model(features, valid):
            return features[:, :, 0] + valid.sum(1)[:, None]

        out = sp.regroup(data, sizes, model)
        self.assertEqual(out, [i + (31 if i < 1023 else 17) for i in range(1040)])
        for invalid in ([1039], [1041, -1], [1040.], []):
            with self.assertRaises(ValueError):
                sp.regroup(data, invalid, model)

    def test_exact_observer_with_fixed_choices(self):
        import numpy as np
        from scratch_net import PrintedModel
        model = PrintedModel("অআA১23").eval()
        blank = np.full((48, 130), 238, dtype=np.uint8)
        raw = blank.copy()
        raw[12:37, 10:55], raw[19:37, 73:118] = 36, 32
        factory = sp.trial.factory("robust")
        lines = [factory(blank), factory(raw), factory(blank), factory(raw)]
        expected = sp.observer.observe(model, lines, "cpu")
        scores = [v[-1] for row in expected for v in row["gaps"]]
        self.assertEqual(len(scores), 2)
        with torch.inference_mode():
            self.assertEqual(sp.read_regions(model, lines, scores, "cpu"), expected)
            out = sp.read_regions(model, lines, [0., -1.], "cpu")
            self.assertEqual([len(x["words"]) for x in out], [0, 2, 0, 1])
            self.assertEqual(sp.decisions("relative", model, model.cuts, lines, "cpu"), scores)
            for arm in ("local", "context"):
                learned = sp.net.Network(arm).eval()
                self.assertEqual(len(sp.decisions(arm, model, learned, lines, "cpu")), len(scores))
                self.assertEqual(sp.decisions(arm, model, learned, [lines[0]], "cpu"), [])
            for invalid in ([1.], [1., float("nan")]):
                with self.assertRaises(ValueError):
                    sp.read_regions(model, lines, invalid, "cpu")
