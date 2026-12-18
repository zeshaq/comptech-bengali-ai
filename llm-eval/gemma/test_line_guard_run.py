"""Schedule, strict path accounting and matched role transitions without a GPU."""
from collections import Counter
from itertools import permutations
from unittest import TestCase, mock
import math
from types import SimpleNamespace

import line_guard_run as run
import line_guard_study as trial
import line_guard_token_check as replay


class Tokenizer:
    def decode(self, ids, **kw):
        return " ".join(map(str, ids))


class Comparison(TestCase):
    def test_crossover(self):
        plan = run.schedule()
        self.assertEqual(len(set(plan)), 960)
        positions, neighbors = Counter(), Counter()
        for i in range(60):
            block = plan[i*16:i*16+16]
            order = [mode for mode, _ in block[::4]]
            self.assertCountEqual(order, run.MODES)
            for j, mode in enumerate(order):
                positions[mode, j] += 1
                self.assertEqual(block[4*j:4*j+4], [(mode, k) for k in range(4*i, 4*i+4)])
            neighbors.update(zip(order, order[1:]))
        self.assertEqual(positions, Counter({(k, i):15 for k in run.MODES for i in range(4)}))
        self.assertEqual(neighbors, Counter({k:15 for k in permutations(run.MODES, 2)}))

    def test_same_inputs(self):
        rows = trial.fixture.build()
        original = b"".join(run.canonical(page) for page, _ in rows)
        stream = run.blind(original, run.PAGES)
        self.assertEqual(len(stream), 960)
        seen = {}
        for ((prompt, _), i), text in zip(run.schedule(), stream, strict=True):
            self.assertEqual(text, seen.setdefault((prompt, i), text))
        self.assertEqual(len(seen), 480)
        with self.assertRaises(ValueError):
            run.blind(original+b"\n", run.PAGES)

    def test_schema_has_no_hints(self):
        self.assertEqual(run.SCHEMA["required"], list(run.prompts.FIELDS))
        self.assertFalse(run.SCHEMA["additionalProperties"])
        for field in run.prompts.FIELDS:
            self.assertEqual(run.SCHEMA["properties"][field],
                             dict(anyOf=[dict(type="integer", enum=list(range(1, 9))), dict(type="null")]))

    def test_only_constraint_changes(self):
        instance = object.__new__(run.Engine)
        instance.sampling = mock.Mock()
        ids = [[9], [10]]
        result = [SimpleNamespace(prompt_token_ids=seq, outputs=[SimpleNamespace(token_ids=[1])]) for seq in ids]
        instance.model = mock.Mock()
        instance.model.generate.return_value = result
        stub = SimpleNamespace(StructuredOutputsParams=lambda **kw: kw)
        with mock.patch.dict("sys.modules", {"vllm.sampling_params":stub}):
            for mode in run.DECODERS:
                self.assertEqual(instance.request(ids, 128, mode), [[1], [1]])
        left, right = [dict(call.kwargs) for call in instance.sampling.call_args_list]
        self.assertEqual(right.pop("structured_outputs"), {"json":run.SCHEMA})
        self.assertEqual(left, right)
        with self.assertRaises(ValueError):
            instance.request(ids[::-1], 128, "free")

    def test_generated_ids_and_replay(self):
        engine = mock.Mock()
        engine.request.return_value = [[77, 1]]*4
        inputs, tok = [[12]]*960, Tokenizer()
        rows, times = run.generate(engine, tok, inputs)
        self.assertEqual(len(times), 240)
        self.assertEqual([c.args[2] for c in engine.request.call_args_list],
                         [mode[1] for mode, _ in run.schedule()[::4]])
        config = dict(input_ids_sha256=run.digest(run.canonical(inputs)), prompt_tokens=[1]*960)
        with mock.patch.object(run.runner, "tokens", return_value=[12]):
            report = replay.verify(tok, ["x"]*960, config, b"".join(map(run.canonical, rows)))
            self.assertEqual(report["rows"], 960)
            rows[39]["text"] = "another"
            with self.assertRaises(ValueError):
                replay.verify(tok, ["x"]*960, config, b"".join(map(run.canonical, rows)))
        engine.request.return_value = [[77, 1, 7]]*4
        with self.assertRaises(ValueError):
            run.generate(engine, tok, inputs)

    def test_batch_receipt(self):
        rows = [dict(key=i, stopped=True, tokens=2, ids=[9, 1], text="9") for i in range(960)]
        lengths = [348 if p == "brief" else 478 for (p, _), _ in run.schedule()]
        times = [.5]*240
        with mock.patch.object(trial, "LIMITS", (348, 478, sum(lengths))):
            _, stats = trial.split(rows, lengths, times)
            for report in stats.values():
                self.assertEqual(report["requests_per_second"], 8.0)
                self.assertEqual(report["output_tokens"], 480)
            for bad in (True, 0.0, math.inf, math.nan):
                with self.assertRaises(ValueError):
                    trial.split(rows, lengths, times[:-1]+[bad])
            for change in (dict(key=False), dict(tokens=True), dict(ids=[1, 1]), dict(ids=[True, 1]),
                           dict(stopped=False), dict(ids=[9, 8]), dict(unknown=2)):
                with self.assertRaises(ValueError):
                    trial.split([{**rows[0], **change}]+rows[1:], lengths, times)

    def test_invalid_to_abstention(self):
        pages = trial.fixture.build()
        bad = dict(text="{}", stopped=True)
        correct = [dict(text=run.canonical(ref["answers"]).decode(), stopped=True) for _, ref in pages]
        transitions = trial.decisions(pages, [bad]*240, correct)
        self.assertEqual(transitions, {k:{"invalid_to_correct":n} for k, n in
                                       zip(trial.metrics.REASONS, (360, 168, 96, 96), strict=True)})
