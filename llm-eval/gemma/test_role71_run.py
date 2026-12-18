from hashlib import sha256
import json
import unittest
from unittest.mock import patch

import role71_run as r
import role71_input as blind
from test_role71_model import READY, receipt

if READY:
    import role71_predict as small


def example():
    text = receipt()
    return dict(id=sha256(text.encode()).hexdigest(), lines=text.splitlines())


class Input(unittest.TestCase):
    def test_exact(self):
        raw = r.canonical(example())
        self.assertEqual(blind.decode(raw, r.digest(raw), 1), [(example()["id"], receipt())])
        for expected, n in [(r.PAGES, 1), (r.digest(raw), 2)]:
            with self.assertRaises(ValueError):
                blind.decode(raw, expected, n)

    def test_reject(self):
        obj = example()
        raw = r.canonical(obj)
        for bad in (raw*2, b'{"id": 0, '+raw[1:], r.canonical(dict(obj, id="missing")),
                    r.canonical(dict(obj, lines=obj["lines"][:-1])), r.canonical(dict(obj, targets=[])),
                    r.canonical(dict(obj, lines=["x\n"]*8))):
            with self.assertRaises(ValueError):
                blind.decode(bad, r.digest(bad), 1)

    def test_prompt_substitution(self):
        raw = r.canonical(example())
        with self.assertRaises(ValueError):
            r.blind(raw, r.digest(raw))
        with patch.object(r, "N", 1), patch.object(r, "PAGES", r.digest(raw)):
            with self.assertRaises(ValueError):
                r.blind(raw, r.digest(raw))


class Stub:
    def decode(self, ids, **kwargs):
        return str(ids)

    def request(self, ids, limit, mode):
        if mode != "schema" or limit != 128 or len(ids) != 4:
            raise ValueError
        return [[i[0], 1] for i in ids]


class Gemma(unittest.TestCase):
    def test_paths(self):
        for bad in ([True], [3], [1, 1], [4, 1, 50], [3]*129, [-1, 1], [3.0, 1]):
            with self.assertRaises(ValueError):
                r.decode(Stub(), 0, bad)
        self.assertFalse(r.decode(Stub(), 0, [3]*128)["stopped"])
        self.assertTrue(r.decode(Stub(), 0, [3]*127+[106])["stopped"])

    def test_replay(self):
        stub = Stub()
        ids = [[i+1000] for i in range(r.N)]
        rows, timings = r.generate(stub, stub, ids)
        self.assertEqual(len(timings), 96)
        self.assertEqual([x["ids"][0] for x in rows], [x[0] for x in ids])
        config = dict(input_ids_sha256=r.digest(r.canonical(ids)), prompt_tokens=[1]*r.N, rules=r.rules(),
                      inputs_sha256=r.PAGES, prompts_sha256=r.TEXTS, scripts=r.sources())
        raw = b"".join(map(r.canonical, rows))
        self.assertEqual(r.replay(stub, ids, config, raw)["answers"], r.digest(raw))
        for altered, out in [(ids[1:]+ids[:1], raw), (ids, raw[:-1]), (ids, raw.replace(b"1000", b"1001", 1))]:
            with self.assertRaises(ValueError):
                r.replay(stub, altered, config, out)


@unittest.skipUnless(READY, "CPU training dependencies required")
class Small(unittest.TestCase):
    def test_predict_blind(self):
        values = [.51, .5, .2, .6, .7, .7]
        nets = dict.fromkeys(small.model.MODELS[1:])
        with patch.object(small.model, "linear_scores", return_value=small.model.np.array(values)), \
             patch.object(small.model, "neural_scores", return_value=values):
            raw, times = small.answer([(example()["id"], receipt())], ("", None, nets))
            self.assertIsInstance(times["parse"], float)
            record = json.loads(raw)
            self.assertEqual(set(record), {"id", "answers", "claims"})
            self.assertEqual(len(record["claims"]), 6)
            fields = small.model.syntax.FIELDS
            self.assertEqual(record["answers"]["ensemble"], dict(zip(fields, [2, 5, None])))
            self.assertEqual(set(record["answers"]), set(small.model.READERS))
            values[-1] = .8
            with self.assertRaises(ValueError):
                small.answer([(example()["id"], receipt())], ("", None, nets))

    def test_dev_separate(self):
        raw = r.canonical(dict(example(), targets=[1, None, 3]))
        with self.assertRaises(ValueError):
            small.internal(raw)
        with patch.object(small, "DEV", r.digest(raw)), patch.dict(small.COUNT, internal=1):
            data, key = small.internal(raw)
            self.assertEqual(r.digest(data), key)
            self.assertEqual(json.loads(data), example())
