"""Synthetic task and gradient checks for role and status supervision. No author vocabulary."""
from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import role93_data as data

READY = all(find_spec(m) for m in ("torch", "numpy", "sklearn", "safetensors"))
if READY:
    import role93_model as model
    import torch


def mock(n):
    return [dict(field=kind, values=["term "+kind+" "+chr(65+i//26)+chr(65+i%26)+" "+name
                                    for name in data.ROLES])
            for kind in data.FIELDS for i in range(n)]


class Construction(unittest.TestCase):
    def test_pairs(self):
        pairs = data.benchmark(mock(32))
        self.assertEqual(len({x["id"] for x, _ in pairs}), 512)
        group = {}
        for row, key in pairs:
            ref = (key["block"], key["direction"], key["trial"])
            group.setdefault(ref, {})[key["reverse"]] = row, key
            for k, value in key["answers"].items():
                if value:
                    line = row["text"].splitlines()[value["line"]-1]
                    self.assertEqual(line[value["start"]:value["end"]], value["literal"])
                same = key["cases"][k] in ("equal_inactive", "absent_equal", "duplicate")
                values = [o["literal"] for o in key["occurrences"] if o["field"] == k]
                self.assertEqual(len(set(values)) == 1, same)
                self.assertEqual(value is None, key["cases"][k] in ("absent", "absent_equal", "conflict", "duplicate"))
        self.assertEqual(len(group), 256)
        for both in group.values():
            a, u = both[False]
            b, v = both[True]
            self.assertEqual(a["text"].splitlines(), b["text"].splitlines()[::-1])
            for left, right in zip(u["occurrences"], v["occurrences"][::-1], strict=True):
                self.assertEqual(dict(left, line=9-left["line"]), right)

    def test_bad_data(self):
        for value in ("", " extra", "1", "X—Y", "a:b", "0", "₹"*129, "ট\nখ", "x\u200d"):
            rows = mock(32)
            rows[1]["values"][1] = value
            with self.assertRaises(ValueError):
                data.validate(rows, 32)
        rows = mock(32)
        rows[2]["values"] = [s.lower() for s in rows[1]["values"]]
        with self.assertRaises(ValueError):
            data.validate(rows, 32)

    def test_blind(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp)/"input"
            pairs = data.benchmark(mock(32))
            pin = data.save(file, b"".join(data.encode(row) for row, _ in pairs))
            file.chmod(0o600)
            self.assertEqual(len(data.blind(file, pin)), 512)
            pairs[1][0]["case"] = 0
            file.write_bytes(b"".join(data.encode(row) for row, _ in pairs))
            with self.assertRaises(ValueError):
                data.blind(file, data.fingerprint(file))


@unittest.skipUnless(READY, "Torch CPU environment required")
class Network(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                                    MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"))
        model.environment()

    def test_training(self):
        alphabet, ids, bits = model.table(data.training(mock(384)))
        self.assertEqual(ids.shape, (4608, 129))
        self.assertEqual(int(ids.eq(1).sum()), 0)
        self.assertEqual(model.labels(bits, "direct").sum(0).tolist(), [1152, 1152])
        self.assertEqual(model.labels(bits, "separate").sum(0).tolist(), [2304, 2304])
        self.assertEqual(model.base.symbols([(0, "অ")], alphabet)[0, 1].item(), 1)
        records = []
        for arm in ("direct", "separate", "direct"):
            net = model.initial(1217, alphabet)
            start = model.state(net)
            with patch.object(model.base, "EPOCHS", 2):
                losses, order = model.optimize(1217, net, ids[:96], model.labels(bits[:96], arm))
            records.append((start, order, losses, model.state(net)))
        self.assertEqual(records[0], records[-1])
        self.assertEqual(records[0][:2], records[1][:2])
        self.assertNotEqual(records[0][-1], records[1][-1])

    def test_pairing(self):
        for seed in model.base.SEEDS:
            h = model.sha256()
            batches = list(model.schedule(seed, 4608, h))
            self.assertEqual(len(batches), 60)
            for epoch in batches:
                self.assertEqual(len(epoch), 144)
                self.assertTrue(torch.equal(torch.cat(epoch).sort().values, torch.arange(4608)))

    def test_exact_binding_and_ties(self):
        page, key = data.benchmark(mock(32))[0]
        text = page["text"]
        candidates = model.base.candidates(text)
        scores = {tag: [[float(a), float(b)] for a, b in
                       [data.BITS[c["form"]] for c in key["occurrences"]]] for tag in model.TAGS}
        decisions = model.decisions(text, candidates, scores)
        for arm in model.ARMS:
            for k, expected in key["answers"].items():
                self.assertEqual(decisions[arm][data.MAPPING[k]], expected["line"] if expected else None)
        ties = {tag: [[1., .5]] * 6 for tag in model.TAGS}
        decisions = model.decisions(text, candidates, ties)
        self.assertEqual(decisions["separate"], decisions["null"])
        ties[model.TAGS[0]][0] = [.7, float("inf")]
        with self.assertRaises(ValueError):
            model.decisions(text, candidates, ties)
