"""CPU-only dispatch doubles and numeric checks. No model or CUDA calls."""
from copy import deepcopy
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import bench_ocr_varlen as var


class Tensor:
    is_cuda = True
    requires_grad = False
    dtype = "bf16"
    device = NS(index=0)

    def __init__(self, *shape):
        self.shape = shape

    def view(self, shape):
        return Tensor(*shape)

    def stride(self):
        return (1152, 72, 1)

    def reshape(self, *shape):
        return Tensor(*shape)

    def contiguous(self):
        return self


class Attention:
    config = NS(_attn_implementation="sdpa")
    training = is_causal = False
    num_heads, head_dim, num_key_value_groups = 16, 72, 1
    scaling, attention_dropout = 72**-.5, 0.

    @staticmethod
    def forward(*args):
        raise AssertionError("Stock path in packed scope")

    q_proj = k_proj = v_proj = out_proj = staticmethod(lambda x: x)


class Encoder:
    def __init__(self):
        self.config = NS(_attn_implementation="sdpa", hidden_size=1152, num_attention_heads=16,
                         num_hidden_layers=27, spatial_merge_size=2)
        self.training = False
        self.layers = [NS(self_attn=Attention()) for _ in range(27)]
        self.register_forward_pre_hook = Mock()
        self.register_forward_hook = Mock()


def setup(grids):
    torch = NS(is_inference_mode_enabled=lambda: True, bfloat16="bf16", int32="int32", int64="int64",
               tensor=lambda v, device, dtype: NS(data=v, dtype=dtype, device=device))
    source = NS(PaddleOCRVLForConditionalGeneration=NS, PaddleOCRVisionEncoder=Encoder,
                PaddleOCRVisionAttention=Attention, apply_rotary_pos_emb_vision=lambda q, k, c, s: (q, k))
    encoder = Encoder()
    model = NS(training=False, dtype="bf16", model=NS(visual=NS(vision_model=NS(encoder=encoder)),
               projector=NS(merge_kernel_size=(2, 2), linear_2=NS(out_features=1024))))
    op = Mock(side_effect=lambda q, *args, **kw: (q, None, None, None, None))
    return var.Packed(torch, source, op, grids), model, encoder


def inputs(grid, count):
    tensor = Tensor(len(grid), 3)
    tensor.dtype = "int64"
    tensor.tolist = lambda: grid
    return dict(grid_thw=tensor, inputs_embeds=Tensor(count, 1152), attention_mask=None)


class Dispatch(unittest.TestCase):
    def test_lengths(self):
        self.assertEqual(var.offsets([[1, 4, 6], [1, 8, 4], [1, 2, 2]]), [0, 24, 56, 60])
        for bad in ([], [[1, 2]], [[0, 2, 2]], [[2, 4, 4]], [[1, 1, 4]], [[1, 2, 0]], [[1, -2, 6]],
                    [[True, 2, 2]], [[1, 4., 2]], [[1, 2**20, 2**11]]):
            with self.assertRaises(ValueError):
                var.offsets(bad)

    def test_one_packed_call_per_block_and_fresh_singleton_offsets(self):
        grids = [[[1, 2, 6], [1, 4, 8]], [[1, 4, 4]]]
        packed, model, encoder = setup(grids)
        previous = None
        with packed.installed(model):
            for grid, n, lengths, maximum in zip(grids, [44, 16], [[0, 12, 44], [0, 16]], [32, 16], strict=True):
                params = inputs(grid, n)
                _, kw = packed.prepare(encoder, (), params)
                self.assertNotIn("cu_seqlens", params)
                cu = kw["cu_seqlens"]
                self.assertIsNot(cu, previous)
                previous = cu
                self.assertEqual((cu.data, cu.dtype), (lengths, "int32"))
                for layer in encoder.layers:
                    output, weights = layer.self_attn.forward(Tensor(n, 1152), cu, [Tensor(n, 72)]*2,
                                                              pixel_values_videos=None)
                    self.assertIsNone(weights)
                    self.assertEqual(output.shape, (n, 1152))
                    args, kwargs = packed.op.call_args
                    self.assertTrue(all(x.shape == (n, 16, 72) for x in args[:3]))
                    self.assertEqual(args[3:], (cu, cu, maximum, maximum, 0., False, False))
                    self.assertEqual(kwargs, dict(scale=72**-.5))
                packed.finish(encoder, (), None)
        self.assertEqual(packed.stats, dict(images=3, patches=60, forwards=2, calls=54))
        encoder.register_forward_pre_hook.return_value.remove.assert_called_once()
        encoder.register_forward_hook.return_value.remove.assert_called_once()
        self.assertTrue(all("forward" not in vars(layer.self_attn) for layer in encoder.layers))

    def test_real_video_or_non_null_placeholder_fails(self):
        grid = [[1, 4, 4]]
        for value in (False, Tensor(16, 1152), []):
            state, model, enc = setup([grid])
            with self.assertRaisesRegex(ValueError, "Video input"), state.installed(model):
                _, kwargs = state.prepare(enc, (), inputs(grid, 16))
                enc.layers[0].self_attn.forward(Tensor(16, 1152), kwargs["cu_seqlens"],
                                               [Tensor(16, 72)]*2, pixel_values_videos=value)
            state.op.assert_not_called()

    def test_fail_closed_and_restore(self):
        grid = [[1, 2, 6], [1, 4, 8]]
        for bad in (dict(attention_dropout=.1), dict(num_heads=8), dict(head_dim=64), dict(training=True),
                    dict(is_causal=True), dict(num_key_value_groups=2)):
            packed, model, enc = setup([grid])
            vars(enc.layers[-1].self_attn).update(bad)
            with self.assertRaises(ValueError), packed.installed(model):
                self.fail("Invalid architecture installed")
            self.assertTrue(all("forward" not in vars(layer.self_attn) for layer in enc.layers))
        for change in (dict(cu_seqlens=None), dict(attention_mask=object()), dict(position_ids=object()),
                       dict(inputs_embeds=Tensor(9, 1152)), inputs(grid[::-1], 44)):
            packed, model, enc = setup([grid])
            with self.assertRaises(ValueError), packed.installed(model):
                packed.prepare(enc, (), dict(inputs(grid, 44), **change))
            packed.op.assert_not_called()

    def test_wrong_layer_stale_cu_stride_mask_and_dtype(self):
        grid = [[1, 4, 4]]
        for bad in ("order", "offset", "stride", "mask", "dtype", "short"):
            state, model, enc = setup([grid])
            with self.assertRaises(ValueError), state.installed(model):
                state.prepare(enc, (), inputs(grid, 16))
                if bad == "short":
                    continue
                attn = enc.layers[int(bad == "order")].self_attn
                if bad == "stride":
                    q = Tensor(16, 1152)
                    q.view = lambda shape: NS(shape=shape, is_cuda=True, dtype="bf16", requires_grad=False,
                                              device=Tensor.device, stride=lambda: (1, 2, 3))
                    attn.q_proj = lambda _: q
                x = Tensor(16, 1152)
                if bad == "dtype":
                    x.dtype = "float"
                args = dict(attention_mask=object()) if bad == "mask" else {}
                attn.forward(x, object() if bad == "offset" else state.cu, [Tensor(16, 72)]*2, **args)
            state.op.assert_not_called()



@unittest.skipUnless(find_spec("numpy"), "numeric feature audit requires NumPy")
class Audit(unittest.TestCase):
    def test_bits_error_and_numerics(self):
        import numpy as np

        x = np.array([[0x3f80, 0x4000, 0]], dtype=np.uint16)
        y = np.array([[0x3f80, 0x4040, 0x8000]], dtype=np.uint16)
        stats = var.difference(x, y)
        self.assertEqual((stats["values"], stats["changed"], stats["changed_pct"]), (3, 2, 200/3))
        self.assertEqual(stats["max_abs"], 1)
        self.assertAlmostEqual(stats["rms"], (1/3)**.5)
        self.assertAlmostEqual(stats["cosine"], 7/(50**.5))
        for bad in (x[:, :-1], x.astype(float), x*0, x | 0x7f80, x | 0x7fff):
            with self.assertRaises(ValueError):
                var.difference(x, bad)

    def test_specific_perturbation_must_be_effective_and_isolated(self):
        import numpy as np

        before = np.zeros((6, 5), dtype=np.uint16)
        bounds = [0, 4, 16, 24]
        with self.assertRaises(ValueError):
            var.isolated(before, before, bounds, 1)
        after = before.copy()
        after[1:4] += 1
        var.isolated(before, after, bounds, 1)
        for i in (0, 4, 5):
            leak = after.copy()
            leak[i, 3] += 1
            with self.assertRaises(ValueError):
                var.isolated(before, leak, bounds, 1)


class Gate(unittest.TestCase):
    def setUp(self):
        self.proof = dict(n=3, batch_size=2, input_sha256="a"*64)
        self.report = dict(proof=deepcopy(self.proof), elapsed_seconds=1.,
                           feature_sha256=dict(stock="d"*64, packed="d"*64),
                           images=[dict(index=i, grid=[1, 2, 2], values=1024, changed=0, changed_pct=0,
                                        max_abs=0., rms=0., cosine=1.) for i in range(3)],
                           batches=[dict(n=n, patches=n*4, probes=p, seconds=dict(stock=.1, packed=.2))
                                    for n, p in ((2, 2), (1, 0))])

    def test_order_authentication_and_probes(self):
        grids = var.validate(self.report, self.proof)
        self.assertEqual(grids, [[[1, 2, 2]]*2, [[1, 2, 2]]])
        self.assertEqual(var.totals(self.report)["probes"], 2)
        for section, patch in (("images", dict(index=2)), ("images", dict(changed=1)),
                               ("images", dict(values=1025)), ("images", dict(grid=[1, 4, 8])),
                               ("images", dict(rms=1.)), ("images", dict(cosine=float("nan"))),
                               ("batches", dict(probes=1)), ("batches", dict(patches=9)),
                               ("batches", dict(seconds=dict(stock=.1, packed=float("inf"))))):
            changed = deepcopy(self.report)
            changed[section][0].update(patch)
            with self.assertRaises(ValueError):
                var.validate(changed, self.proof)
        with self.assertRaises(ValueError):
            var.validate(self.report, dict(self.proof, input_sha256="b"*64))
        self.report["batches"].pop()
        with self.assertRaises(ValueError):
            var.validate(self.report, self.proof)

    def test_singleton_only_requires_synthetic_pair(self):
        self.proof.update(n=1, batch_size=1)
        self.report.update(proof=self.proof, images=self.report["images"][:1], batches=self.report["batches"][1:])
        with self.assertRaises(ValueError):
            var.validate(self.report, self.proof)
        self.report["batches"][0]["probes"] = 2
        self.assertEqual(var.validate(self.report, self.proof), [[[1, 2, 2]]])

    def test_unapproved_audit_never_starts(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "audit.json"
            path.write_text(json.dumps(self.report))
            with self.assertRaisesRegex(ValueError, "Unapproved"):
                var.run(NS(audit_file=path, audit_sha="f"*64), self.proof, None, None, None)

    def test_benchmark_warmup_counts_and_effective_kernel(self):
        grids = var.validate(self.report, self.proof)
        self.proof.update(revision="r", gpu_uuid="u", seed=42, dtype="torch.bfloat16")
        self.report["proof"] = self.proof
        for graph in (False, True):
            packed, model, enc = setup([])

            def fake_run(options, adapt):
                extra = adapt(model)
                for grid in (grids[0], *grids):
                    n = 4*len(grid)
                    _, kw = enc.register_forward_pre_hook.call_args.args[0](enc, (), inputs(grid, n))
                    for layer in enc.layers:
                        layer.self_attn.forward(Tensor(n, 1152), kw["cu_seqlens"], [Tensor(n, 72)]*2)
                    enc.register_forward_hook.call_args.args[0](enc, (), None)
                options.out.mkdir()
                result = dict(self.proof, **extra, vision_attention="sdpa", text_attention="sdpa", batches=2)
                (options.out / "summary.json").write_text(json.dumps(result))

            with TemporaryDirectory() as directory, patch.object(var.bench, "run", fake_run), \
                    patch.object(var.graph, "install", return_value={}) as install, patch("builtins.print"):
                path = Path(directory) / "audit.json"
                path.write_text(json.dumps(self.report))
                args = NS(audit_file=path, audit_sha=var.digest(path), out=path.parent / "run", graph=graph)
                var.run(args, self.proof, packed.torch, packed.source, packed.op)
                result = json.loads((args.out / "summary.json").read_text())
                self.assertEqual(install.call_count, int(graph))
                self.assertEqual(result["vision_attention"], var.KERNEL)
                self.assertEqual(result["vision_varlen"]["counts"], dict(forwards=3, images=5, patches=20, calls=81))
                self.assertEqual(result["vision_varlen"]["audit_sha256"], args.audit_sha)


if __name__ == "__main__":
    unittest.main()
