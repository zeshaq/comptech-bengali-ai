"""Synthetic CPU contracts. The optional tensor check needs only the existing Torch wheel."""
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import bench_ocr_greedy as run

try:
    import torch
except ImportError:
    torch = None


class BudgetTests(unittest.TestCase):
    def test_poll_tail_never_passes_cap(self):
        class Probe:
            def __init__(self, stop):
                self.stop = NS(item=lambda: stop if self.issued >= stop else 0)
                self.issued = 1

            def launch(self):
                self.issued += 1

        for length in (2, 3, 8, 9, 10, 253, 255, 256, 257):
            for poll in (1, 2, 4, 8):
                state = Probe(length)
                visible, issued, checks = run.finish(state, poll)
                self.assertEqual(visible, min(length, 256))
                self.assertEqual(checks, 1 + (visible - 1 + poll - 1) // poll)
                self.assertEqual(issued, min(256, 1 + (checks-1)*poll))
                self.assertEqual(issued, state.issued)

    def test_inconsistent_completion_rejected(self):
        for invalid in (1, 6):
            with self.assertRaises(ValueError):
                run.finish(NS(stop=NS(item=lambda: invalid), launch=lambda: None), 4)

    def test_normal_pad_separate_from_tail(self):
        ids = [[2, 0, 0], [5, 2, 0], [8, 6, 2]]
        timing = dict(n=3, padded_input_width=110, tokens=6)
        row = run.batch_report(ids, timing, 512, (3, 5, 2), 1, 2, 4)
        self.assertEqual((row["tokens"], row["pad_slots"], row["tail_steps"], row["tail_slots"]), (6, 3, 2, 6))
        self.assertEqual(row["ids_sha256"], sha256(b"[[2,0,0],[5,2,0],[8,6,2]]").hexdigest())
        self.assertEqual(row["eager"], 2)
        graph = run.batch_report(ids, timing, 512, (3, 3, 3), 0, 0, 1)
        self.assertEqual(row["ids_sha256"], graph["ids_sha256"])
        self.assertEqual(graph["tail_slots"], 0)
        for bad in ([[2, 0, 9], *ids[1:]], [*ids[:2], [8, 6, 4]], ids[::-1][:2]):
            with self.assertRaises(ValueError):
                run.batch_report(bad, timing, 512, (3, 5, 2), 1, 2, 4)

    def test_immediate_eos_and_full_cap(self):
        for seq in ([2], [7]*256, [7]*255 + [2]):
            n = len(seq)
            timing = dict(n=1, padded_input_width=400, tokens=n)
            result = run.batch_report([seq], timing, 655, (n, n, n), 0, n-1, 1)
            self.assertEqual((result["tokens"], result["tail_slots"]), (n, 0))
            with self.assertRaises(ValueError):
                run.batch_report([seq], timing, 654, (n, n, n), 0, n-1, 1)

    def test_exact_generation_configuration(self):
        class MaxLength:
            max_length = 268

        class EOS:
            eos_token_id = object()

        stops = NS(MaxLengthCriteria=MaxLength, EosTokenCriteria=EOS)
        settings = dict(do_sample=False, num_beams=1, num_return_sequences=1, return_dict_in_generate=False,
                        is_assistant=False, prefill_chunk_size=None, use_cache=True,
                        cache_implementation="static", max_cache_len=512, max_new_tokens=256, max_length=268,
                        pad_token_id=0, eos_token_id=2, _eos_token_tensor=EOS.eos_token_id)
        valid = [MaxLength(), EOS()]
        run.validate(NS(**settings), 12, [], valid, stops)
        for key, value in (("num_beams", 2), ("do_sample", True), ("eos_token_id", 9),
                           ("max_new_tokens", 255), ("max_length", 267), ("cache_implementation", "dynamic"),
                           ("return_dict_in_generate", True), ("_eos_token_tensor", object())):
            with self.assertRaises(ValueError):
                run.validate(NS(**dict(settings, **{key:value})), 12, [], valid, stops)
        for processors, criteria in (([object()], valid), ([], valid[::-1]), ([], valid+[object()])):
            with self.assertRaises(ValueError):
                run.validate(NS(**settings), 12, processors, criteria, stops)

    def test_two_warmups_then_one_capture(self):
        runtime = Mock()
        runtime.cuda.stream.return_value = nullcontext()
        runtime.cuda.graph.return_value = nullcontext()
        stats = dict(replays=0, captures=0)
        graph = run.Step(None, runtime, object(), stats)
        graph.forward = Mock()
        for _ in range(5):
            graph.launch()
        self.assertEqual(stats, dict(replays=3, captures=1))
        self.assertEqual(graph.forward.call_count, 3)
        self.assertEqual(graph.graph.replay.call_count, 3)

    def test_runner_observers_are_scoped_and_restore_on_failure(self):
        with TemporaryDirectory() as tmp:
            args = NS(strategy="graph", poll=1)
            root = Path(tmp)
            predict, decode = run.bench.predict, run.bench.decode
            with patch.object(run.bench, "run", side_effect=ValueError("aborted")):
                with self.assertRaisesRegex(ValueError, "aborted"):
                    run.record(args, None, None, (), root)
            self.assertIs(run.bench.predict, predict)
            self.assertIs(run.bench.decode, decode)

    def test_record_warmup_and_two_measured_batches(self):
        class Model:
            dtype = "bf16"
            config = NS(text_config=NS(_attn_implementation="sdpa"), vision_config=NS(_attn_implementation="sdpa"))
            _cache = NS(get_max_length=lambda: 512)

        runtime, tr = NS(bfloat16="bf16"), NS(PaddleOCRVLForConditionalGeneration=Model)
        stats = dict(captures=0, replays=0)
        args = NS(strategy="graph", poll=1)

        def predict(proc, model, paths, runtime):
            for _ in paths:
                run.bench.decode(proc, [9, 2])
            return [], dict(n=len(paths), padded_input_width=10, tokens=len(paths)*2)

        def invoke(args, adapt):
            model = Model()
            adapt(model)
            for n in (2, 2, 1):
                run.bench.predict(NS(decode=lambda *a, **kw: ""), model, range(n), runtime)
            (args.out / "summary.json").write_text(json.dumps(dict(n=3, batches=2, tokens=6)))

        with (TemporaryDirectory() as tmp, patch.object(run.bench, "predict", predict),
              patch.object(run.bench, "run", invoke),
              patch.object(run.stock, "install", return_value={"decode_experiment": stats})):
            trace = run.record(args, runtime, tr, (), Path(tmp))["greedy_experiment"]
        self.assertEqual(trace["measured"]["tokens"], 6)
        self.assertEqual(trace["warmup"]["ids_sha256"], trace["batches"][0]["ids_sha256"])
        self.assertLessEqual(trace["start_utc"], trace["end_utc"])
        self.assertGreaterEqual(trace["span_seconds"], 0)


@unittest.skipUnless(torch is not None, "Optional CPU check in pinned Torch environment")
class TensorTests(unittest.TestCase):
    def test_real_tensor_step_left_padding_staggered_eos_and_reuse(self):
        expected = unittest.TestCase()
        cursor = torch.tensor(4)
        cache = NS(get_max_length=lambda: 512, get_seq_length=lambda: cursor)

        class Model:
            device = torch.device("cpu")

            def __call__(self, input_ids, position_ids, attention_mask, **options):
                expected.assertIs(options["past_key_values"], cache)
                index = int(cursor) - self.width
                expected.assertTrue(torch.equal(position_ids, self.base + index))
                for row, pad in enumerate([1, 2, 0]):
                    want = [False]*pad + [True]*(int(cursor)+1-pad) + [False]*(511-int(cursor))
                    expected.assertEqual(attention_mask[row, 0, 0].tolist(), want)
                selected = [[2, 7, 4], [0, 2, 5], [0, 0, 2], [0, 0, 0]]
                expected.assertEqual(input_ids[:, 0].tolist(), selected[index])
                winners = [8, 2, 5] if not index else [7, 7, 2]
                logits = torch.zeros((3, 1, 10), dtype=torch.bfloat16)
                for row, choice in enumerate(winners):
                    logits[row, 0, choice] = 1
                logits[1, 0, 9] = 1  # exercise lowest-index tie break
                cursor.add_(1)
                return NS(logits=logits, past_key_values=cache)

        model = Model()
        with patch.object(torch.cuda, "Stream", return_value=object()):
            step = run.Step(model, torch, cache, {})
        step.launch = step.forward
        for width in (4, 11):
            model.width = width
            cursor.fill_(width)
            mask = torch.zeros((3, 1, 1, 512), dtype=torch.bool)
            for row, pad in enumerate([1, 2, 0]):
                mask[row, 0, 0, pad:width+1] = True
            model.base = torch.arange(12).view(4, 3, 1) + width
            prepared = dict(past_key_values=cache, use_cache=True, logits_to_keep=1,
                            position_ids=model.base, input_ids=torch.tensor([[2], [7], [4]]),
                            attention_mask=mask, pixel_values=None, pixel_values_videos=None)
            step.reset(prepared, 3)
            self.assertEqual(run.finish(step, 4), (3, 5, 2))
            self.assertEqual(step.output[:, :5].tolist(), [[2, 0, 0, 0, 0], [7, 2, 0, 0, 0], [4, 5, 2, 0, 0]])
            self.assertEqual(cursor.item(), width + 4)
            for k, value in (("input_ids", torch.ones((3, 1))), ("attention_mask", mask.long()),
                             ("pixel_values", object()), ("past_key_values", object())):
                with self.assertRaises(ValueError):
                    step.reset(dict(prepared, **{k: value}), 3)


if __name__ == "__main__":
    unittest.main()
