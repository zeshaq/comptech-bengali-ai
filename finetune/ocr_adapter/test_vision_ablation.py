"""Artificial adapter headers and synthetic mutable projections. No weights or GPU needed."""
from contextlib import nullcontext
from copy import deepcopy
import json
import math
from types import SimpleNamespace as NS
import unittest

import vision_ablation as ab


def archive(change=None, bad_float=False):
    header = {"__metadata__": dict(base_revision=ab.BASE, format="ocr-lora-vision4-1")}
    size = 0
    for name, shape in ab.shapes().items():
        end = size + 4 * math.prod(shape)
        header[name] = dict(dtype="F32", shape=shape, data_offsets=[size, end])
        size = end
    if change:
        change(header)
    meta = json.dumps(header).encode()
    meta += b" " * (-len(meta) % 8)
    first = b"\0\0\xc0\x7f" if bad_float else bytes(4)
    return len(meta).to_bytes(8, "little") + meta + first + bytes(size-4)


def architecture():
    def stack(n):
        return NS(layers=[NS(self_attn=NS(attention_dropout=0., config=NS(_attn_implementation="sdpa")))
                          for _ in range(n)])
    body = NS(language_model=stack(18), visual=NS(vision_model=NS(encoder=stack(27))))
    module = NS(training=False)
    return NS(model=body, modules=lambda: [module])


class Buffer:
    """Stand in for a BF16 matrix with distinct byte identities, shapes and copies."""
    def __init__(self, key, shape):
        self.data, self.shape = key.encode(), shape
        self.device, self.dtype = "cuda:0", "bf16"

    def same(self, *args):
        return self

    detach = contiguous = view = cpu = numpy = same

    def tobytes(self):
        return self.data

    def data_ptr(self):
        return id(self)

    def to(self, device, copy):
        assert device == "cpu" and copy
        return deepcopy(self)

    def copy_(self, other):
        self.data = other.data


def installation():
    model = architecture()
    layers = {key: NS(weight=Buffer(key, dims[1:])) for key, dims in ab.matrices().items()}
    model.get_submodule = layers.__getitem__

    def joint(net, directory, revision):
        assert net is model and revision == ab.BASE
        net._ocr_adapter_attached = True
        for item in layers.values():
            item.weight.data += b"-merged"
        return dict(adapter_sha256=ab.ADAPTER)

    torch = NS(isfinite=lambda t: NS(all=lambda: NS(item=lambda: True)), no_grad=nullcontext,
               nn=NS(Linear=NS), uint8="uint8", bfloat16="bf16")
    return model, NS(merge=joint), torch


class Application(unittest.TestCase):
    def test_expected_inventory_and_finite_values(self):
        payload = ab.inventory(archive())
        self.assertEqual(len(payload), 176)
        self.assertEqual(sum(math.prod(t["shape"]) for t in payload.values()), 3096576)
        self.assertEqual(sum(1 for k in payload if k.startswith("model.visual.")), 32)
        self.assertEqual(ab.lock_record(payload)["tensors"], payload)
        with self.assertRaises(ValueError):
            ab.inventory(archive(bad_float=True))
        first = next(iter(payload))
        for change in (lambda h: h.pop(first), lambda h: h[first].update(dtype="BF16"),
                       lambda h: h[first].update(shape=[1024, 16]), lambda h: h[first].update(data_offsets=[1, 2]),
                       lambda h: h["__metadata__"].update(format="ocr-lora-1")):
            with self.assertRaises(ValueError):
                ab.inventory(archive(change))

    def test_exact_active_and_inactive_bytes_and_repeat_guard(self):
        aggregates = {}
        for branch, active in ab.BRANCHES.items():
            model, adapter, torch = installation()
            evidence = ab.merge(model, None, branch, adapter, torch)
            aggregates[branch] = ab.weights(branch, evidence)
            self.assertEqual(len(evidence), 88)
            for name, (side, _, _) in ab.matrices().items():
                expected = name.encode() + (b"-merged" if side in active else b"")
                self.assertEqual(model.get_submodule(name).weight.data, expected)
                self.assertEqual(evidence[name]["applied"], ab.digest(expected))
            with self.assertRaises(ValueError):
                ab.merge(model, None, branch, adapter, torch)
        for side in ("text", "visual"):
            for branch, active in ab.BRANCHES.items():
                endpoint = "full" if side in active else "none"
                self.assertEqual(aggregates[branch][side]["applied"], aggregates[endpoint][side]["applied"])

    def test_wrong_device_unrestored_and_missing_projections(self):
        model, adapter, torch = installation()
        key = next(iter(ab.matrices()))
        model.get_submodule(key).weight.device = "cuda:1"
        with self.assertRaises(ValueError):
            ab.merge(model, None, "none", adapter, torch)
        model, adapter, torch = installation()
        evidence = ab.merge(model, None, "visual", adapter, torch)
        with self.assertRaises(ValueError):
            ab.weights("text", evidence)
        evidence[key]["applied"] = evidence[key]["joint"]
        with self.assertRaises(ValueError):
            ab.weights("visual", evidence)
        del evidence[key]
        with self.assertRaises(ValueError):
            ab.weights("full", evidence)

    def test_dropout_guard_on_every_layer(self):
        model = architecture()
        for stack in (model.model.language_model, model.model.visual.vision_model.encoder):
            stack.layers[0].self_attn.attention_dropout = .1
            with self.assertRaises(ValueError):
                ab.check_eval(model)
            stack.layers[0].self_attn.attention_dropout = 0.
        model.modules()[0].training = True
        with self.assertRaises(ValueError):
            ab.check_eval(model)
        model.modules = lambda: [type("Dropout", (), dict(p=.2, training=False))()]
        with self.assertRaises(ValueError):
            ab.check_eval(model)


if __name__ == "__main__":
    unittest.main()
