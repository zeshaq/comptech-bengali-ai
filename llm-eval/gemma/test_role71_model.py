from copy import deepcopy
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

READY = all(find_spec(name) for name in ("numpy", "torch", "safetensors", "sklearn"))
if READY:
    import torch
    import role71_model as m


def receipt():
    return "\n".join(["এখানে", "নম্বর : ক/০০১০০", "অন্য : খ-০০১০০", "মোট : ৩ টাকা",
                      "আর : ৭ টাকা", "দিন : ১১.০৫.২০২১", "দিন : ০২.০৪.২০২১", "শেষ"])


@unittest.skipUnless(READY, "CPU training dependencies required")
class Reader(unittest.TestCase):
    def test_exclusion(self):
        text = receipt()
        rows = m.candidates(text)
        self.assertEqual(len(rows), 6)
        other = text.replace("০০১০০", "12345").replace("৩", "8").replace("২০২১", "2019")
        self.assertEqual([x[1] for x in rows], [x[1] for x in m.candidates(other)])
        self.assertEqual([x[1] for x in rows][::-1],
                         [x[1] for x in m.candidates("\n".join(text.splitlines()[::-1]))])
        with self.assertRaises(ValueError):
            m.candidates(text.replace("ক/", ""))

    def test_decision(self):
        text = receipt()
        rows = m.candidates(text)
        p = {key: dict.fromkeys(m.MODELS, .9 if i % 2 else .5) for i, (_,key,*_) in enumerate(rows)}
        answers = m.decide(text, rows, p)
        self.assertEqual(list(answers["ensemble"].values()), [3, 5, None])
        self.assertEqual(set(answers), set(m.READERS))
        p[rows[0][1]]["cnn-1218"] = .99
        updated = m.decide(text, rows, p)
        self.assertIsNone(updated["ensemble"][m.syntax.NUMBER])
        self.assertIsNone(updated["agreement"][m.syntax.NUMBER])
        p[rows[2][1]]["logistic"] = float("nan")
        with self.assertRaises(ValueError):
            m.decide(text, rows, p)

    def test_collect(self):
        text = receipt()
        row = dict(id="a", lines=text.splitlines())
        data = [dict(line=l, field=m.FIELD[k[0]], start=a, end=b, current=bool(l % 2))
                for l, k, a, b in m.candidates(text)]
        payload = [(row, dict(id="a", occurrences=data))]
        keys, counts = m.collect(payload)
        self.assertEqual(len(keys), 5)
        self.assertEqual(sorted(counts), [[0,1]]*2+[[1,0]]*2+[[1,1]])
        bad = deepcopy(payload)
        bad[0][1]["occurrences"][0]["start"] += 1
        with self.assertRaises(ValueError):
            m.collect(bad)

    def test_linear_export(self):
        keys = [(0, "টিকিট"), (1, "টিকিট"), (1, "ফেরত"), (2, "দিন")]
        targets = m.np.array([0.,1.,0.,.35])
        model, n = m.fit_linear(keys, targets)
        self.assertLess(n, 500)
        output = m.linear_scores(json.loads(m.encode(model)), keys)
        self.assertTrue(0 < output[0] < output[1] < 1)
        self.assertTrue(m.np.isfinite(m.linear_scores(model, [(0, "জ")])).all())

    def test_pad_mask_and_unknowns(self):
        keys = [(0,"রবি"), (2,"জ"*128)]
        data = m.symbols(keys, "রবি")
        self.assertEqual(data.shape, (2,129))
        self.assertEqual(data[0,:5].tolist(), [2, 5, 6, 7, 0])
        self.assertEqual(data[1,0], 4)
        self.assertEqual(data[1,-1], 1)
        net = m.Role(3).eval()
        with torch.no_grad():
            self.assertTrue(torch.allclose(net(data)[:1], net(data[:1, :4]), atol=1e-6))
        with self.assertRaises(ValueError):
            m.symbols([(1, "ণ"*129)], "ণ")

    def test_repeated_fit(self):
        keys = [(i % 3, "ক"*(i+1)) for i in range(35)]
        ids = m.symbols(keys, "ক")
        x = m.np.arange(len(keys)) % 2
        y = torch.tensor(x, dtype=torch.float32)
        with TemporaryDirectory() as tmp, patch.object(m, "EPOCHS", 2):
            folder = Path(tmp)
            first = m.fit_neural(1217, ids, y, 1, folder/"a")
            second = m.fit_neural(1217, ids, y, 1, folder/"b")
            self.assertEqual(first["steps"], 4)
            for key in ("weights", "order", "losses"):
                self.assertEqual(first[key], second[key])
            model = m.Role(1)
            model.load_state_dict(m.load_file(folder/"a"))
            self.assertEqual(len(m.neural_scores(model, ids)), len(keys))
