"""Synthetic exercises for blind prompt ordering, outputs and frozen identities."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import receipt_experiment as protocol
from receipt_experiment import runner


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        if messages[0]["role"] != "user" or kwargs["enable_thinking"]:
            raise ValueError
        return {"input_ids": [1] * len(messages[0]["content"])}

    def decode(self, ids, **kwargs):
        return str(len(ids))


class Engine:
    def generate(self, group, limit):
        return [[42] * x[0] + [1] for x in group]


class ReceiptExercise(unittest.TestCase):
    def test_prompt_stream(self):
        raw = runner.canonical(runner.cases.EXTRACT + "fixture") * 192
        self.assertEqual(len(runner.read_stream(raw, runner.digest(raw))), 192)
        for value in (raw[:-1], raw.replace(b"fixture", b"f", 1), raw + b"\n"):
            with self.assertRaises(ValueError):
                runner.read_stream(value, runner.digest(raw))
        with self.assertRaises(ValueError):
            runner.read_stream(b'1\n' * 192, runner.digest(b'1\n' * 192))
        self.assertEqual(len(runner.tokens(Tokenizer(), "x" * 896)), 896)
        with self.assertRaises(ValueError):
            runner.tokens(Tokenizer(), "x" * 897)

    def test_order_and_transition(self):
        order = protocol.order(8)
        self.assertEqual(order[0::4], [("source", 0), ("ocr", 0), ("ocr", 4), ("source", 4)])
        out, _ = runner.generate(Engine(), Tokenizer(), [[i + 1] for i in range(16)])
        docs = [dict(id=str(i)) for i in range(8)]
        runs, data = protocol.split_outputs(docs, out, [3] * 16, [1., 2., 3., 4.])
        for j, (view, i) in enumerate(order):
            self.assertEqual(runs[view][i], dict(text=str(j + 1), stopped=True, tokens=j + 2, key=str(i)))
        self.assertEqual(data["ocr"]["seconds"], 5.)
        self.assertEqual(data["source"]["batch_p95"], 4.)
        for wrong in (False, 0.0, 2):
            out[0]["key"] = wrong
            with self.assertRaises(ValueError):
                protocol.split_outputs(docs, out, [3] * 16, [1., 2., 3., 4.])

    def test_early_end_and_overflow(self):
        engine = Engine()
        engine.generate = lambda *args: [[11]] * 4
        with self.assertRaises(ValueError):
            runner.generate(engine, Tokenizer(), [[1]] * 4)
        with self.assertRaises(ValueError):
            runner.generate(Engine(), Tokenizer(), [[128]] * 4)

    def test_lock(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "new"
            raw = runner.canonical(runner.cases.EXTRACT + "fixture") * 192
            proof = protocol.stage_inputs(dest, raw)
            self.assertEqual(protocol.verify(dest, raw, proof["lock"])["prompts"], runner.digest(raw))
            (dest / "prompts.jsonl").write_bytes(raw[::-1])
            with self.assertRaises(ValueError):
                protocol.verify(dest, raw, proof["lock"])


if __name__ == "__main__":
    unittest.main()
