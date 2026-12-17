"""CPU-only scheduling tests without OCR packages, models, images or CUDA."""

from contextlib import contextmanager
from importlib.util import find_spec
import random
import threading
from types import SimpleNamespace
import unittest

from train_inputs import Inputs, Prepared, tensor_digest


class Torch:
    """Model thread-local flags so validation mode cannot be inherited accidentally."""

    uint8 = "bytes"

    def __init__(self):
        self.state = threading.local()

    def get_num_threads(self):
        return 4

    def is_inference_mode_enabled(self):
        return getattr(self.state, "inference", False)

    def is_grad_enabled(self):
        return getattr(self.state, "grad", True)

    @contextmanager
    def inference_mode(self, mode=True):
        old = self.is_inference_mode_enabled()
        self.state.inference = mode
        try:
            yield
        finally:
            self.state.inference = old

    @contextmanager
    def set_grad_enabled(self, mode):
        old = self.is_grad_enabled()
        self.state.grad = mode
        try:
            yield
        finally:
            self.state.grad = old


class Tensor:
    def __init__(self, data, device="cpu"):
        self.device = SimpleNamespace(type=device)
        self.data = bytes(data)
        self.shape = (len(self.data),)
        self.dtype = "uint8"

    def numel(self):
        return len(self.data)

    def element_size(self):
        return 1

    def stride(self):
        return (1,)

    def is_inference(self):
        return False

    def contiguous(self):
        return self

    def reshape(self, size):
        assert size == -1
        return self

    def view(self, dtype):
        assert dtype == Torch.uint8
        return self

    def numpy(self):
        return self.data


def encode(rows):
    return {"ids": Tensor(r["id"] for r in rows)}, Tensor(r["id"] % 2 for r in rows)


class InputTests(unittest.TestCase):
    def setUp(self):
        self.torch = Torch()
        self.rows = [{"id": i} for i in range(10)]

    def batches(self):
        return (self.rows[i:i+3] for i in range(0, len(self.rows), 3))

    def test_exact_order_partial_batch_and_validation(self):
        main = threading.get_ident()
        orders = []
        original = random.getstate()
        for mode in ("serial", "prefetch"):
            calls = []

            def record(batch):
                calls.append((threading.get_ident(), self.torch.is_inference_mode_enabled(),
                              self.torch.is_grad_enabled()))
                return encode(batch)

            with Inputs(mode, self.torch) as inputs:
                for validation in (False, True, False):
                    with self.torch.inference_mode(validation), self.torch.set_grad_enabled(not validation):
                        ids = []
                        for rows, item in inputs.stream(self.batches(), record):
                            x, mask = item.take()
                            ids.extend(x["ids"].data)
                            self.assertEqual(mask.data, encode(rows)[1].data)
                            self.assertIsNone(item.values)
                            with self.assertRaises(RuntimeError):
                                item.take()
                        self.assertEqual(ids, list(range(10)))
            self.assertEqual(len({tid for tid, *_ in calls}), 1)
            self.assertEqual(calls[0][0] == main, mode == "serial")
            self.assertEqual([(v, g) for _, v, g in calls],
                             [(False, True)] * 4 + [(True, False)] * 4 + [(False, True)] * 4)
            self.assertEqual(inputs.stats["dev"]["images"], 10)
            self.assertEqual(inputs.stats["train"]["batches"], 8)
            self.assertEqual(inputs.stats["train"]["peak_batch_bytes"], 6)
            orders.append(inputs.summary()["order_sha256"])
        self.assertEqual(orders[0], orders[1])
        self.assertEqual(original, random.getstate())

    def test_one_batch_ahead_no_read_past_end(self):
        started = threading.Event()
        calls = []

        def record(rows):
            calls.append(rows[0]["id"])
            if len(calls) == 2:
                started.set()
            return encode(rows)

        with Inputs("prefetch", self.torch) as inputs:
            iterator = inputs.stream(self.batches(), record)
            _, first = next(iterator)
            self.assertTrue(started.wait(2))
            self.assertEqual(calls, [0, 3])
            first.take()
            for _, item in iterator:
                item.take()
            self.assertEqual(calls, [0, 3, 6, 9])
            self.assertEqual(list(inputs.stream([], record)), [])

    def test_worker_failures_surface_and_pool_closes(self):
        def fault(rows):
            if rows[0]["id"] == 3:
                raise ValueError("bad input")
            return encode(rows)

        with self.assertRaisesRegex(ValueError, "bad input"):
            with Inputs("prefetch", self.torch) as inputs:
                for _, item in inputs.stream(self.batches(), fault):
                    item.take()
        self.assertIsNone(inputs.pool)
        with self.assertRaisesRegex(RuntimeError, "unused"):
            with Inputs("serial", self.torch) as inputs:
                list(inputs.stream(self.batches(), encode))
        with self.assertRaisesRegex(ValueError, "CPU"):
            Prepared(({"ids": Tensor([0], "cuda")}, Tensor([1])), 0., 1)

    @unittest.skipUnless(find_spec("torch"), "real tensor test requires the OCR environment")
    def test_torch_validation_modes_and_exact_noncontiguous_features(self):
        import torch

        def features(rows):
            values = torch.tensor([r["id"] for r in rows])
            pixels = torch.arange(24, dtype=torch.float32).reshape(4, 6).t()
            return {"input_ids": values, "pixels": pixels}, values == 2

        before = torch.get_rng_state()
        signatures = []
        for mode in ("serial", "prefetch"):
            current = []
            with Inputs(mode, torch) as inputs:
                for validation in (False, True):
                    with torch.inference_mode(validation):
                        for _, item in inputs.stream(self.batches(), features):
                            self.assertEqual(item.values[1].is_inference(), validation)
                            current.append(tensor_digest(torch, item))
            signatures.append(current)
        self.assertEqual(signatures[0], signatures[1])
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_digest_covers_every_tensor_and_loss_mask(self):
        def signature(ids, mask, pixels):
            features = {"ids": Tensor(ids), "pixels": Tensor(pixels)}
            return tensor_digest(self.torch, Prepared((features, Tensor(mask)), 0., 1))

        self.assertEqual(len({signature([a], [b], [c]) for a in range(2)
                              for b in range(2) for c in range(2)}), 8)


if __name__ == "__main__":
    unittest.main()
