"""CPU checks for graph invalidation. GPU parity runs are documented separately."""
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from bench_ocr_graph import DecodeGraph


class Cache:
    def get_max_length(self):
        return 512


def tensor(*shape):
    value = Mock(shape=shape, device="cuda", dtype="long")
    value.clone.return_value = Mock(shape=shape, device="cuda", dtype="long")
    return value


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock(training=False, return_value=SimpleNamespace(logits=object()))
        self.torch = Mock()
        self.torch.cuda.graph.side_effect = lambda *a, **kw: nullcontext()
        self.torch.cuda.stream.side_effect = lambda *a: nullcontext()
        self.torch.is_inference_mode_enabled.return_value = True
        self.stats = {"captures": 0, "replays": 0}
        self.step = DecodeGraph(self.model, self.torch, Cache, self.stats)
        self.args = dict(input_ids=tensor(4, 1), attention_mask=tensor(4, 1, 1, 512),
                         position_ids=tensor(4, 4, 1), past_key_values=Cache(),
                         use_cache=True, logits_to_keep=1, return_dict=True)

    def test_capture_replay_and_cache_replacement(self):
        for _ in range(3):
            self.step(**self.args)
        self.assertEqual(self.stats, {"captures": 1, "replays": 1})
        buffers = self.step.buffers
        self.args["input_ids"] = tensor(4, 1)
        result = self.step(**self.args)
        for key, buf in buffers.items():
            buf.copy_.assert_called_once_with(self.args[key])
        self.assertIs(result.past_key_values, self.args["past_key_values"])
        self.assertEqual(self.model.call_count, 3)
        self.assertEqual(self.step.graph.replay.call_count, 2)
        self.args["past_key_values"] = Cache()
        self.step(**self.args)
        self.assertIsNone(self.step.graph)
        self.assertIsNone(self.step.buffers)
        self.assertEqual(self.stats, {"captures": 1, "replays": 2})

    def test_reject_prefill_training_and_dynamic_cache(self):
        for change in [dict(input_ids=tensor(4, 8)), dict(pixel_values=object()), dict(position_ids=tensor(4, 1)),
                       dict(past_key_values=object()), dict(attention_mask=tensor(4, 1, 1, 256))]:
            with self.subTest(change=list(change)), self.assertRaises(ValueError):
                self.step(**dict(self.args, **change))
        self.model.training = True
        with self.assertRaises(ValueError):
            self.step(**self.args)
        self.model.assert_not_called()

    def test_no_replay_after_unexpected_device_or_dtype_change(self):
        for _ in range(3):
            self.step(**self.args)
        self.args["input_ids"].dtype = "unexpected"
        with self.assertRaises(ValueError):
            self.step(**self.args)
        self.assertEqual(self.stats["replays"], 1)


if __name__ == "__main__":
    unittest.main()
