"""Exercise the generated gates with synthetic records. No GPU, model or examples."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from importlib.util import find_spec
from io import StringIO
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import packed_build as build
import packed_gpu as gpu
import packed_run
import packed_schedule as plan
from packed_schedule import canonical, digest
from test_packed_schedule import fixture


def projections():
    keys = [digest(str(i).encode()) for i in range(2063)]
    rng = random.Random(1217)
    rng.shuffle(list(range(15492)))
    order = list(range(1936))
    rng.shuffle(order)
    order.extend(range(1936, 2063))
    tails = {1936: 4, 1987: 1, 2050: 3}
    return dict(first=keys, second=[[keys[j], tails.get(i, 8), 0] for i, j in enumerate(order)],
                storage_bytes=gpu.PAYLOAD, training_hits=1937, changed_images=0,
                eligible_batches=2063, eligible_images=16488, encoded_sha256="b"*64, seconds=1.5)


def synthetic(plan):
    return patch.multiple(gpu, FIRST=digest(canonical(plan["first"])),
                          SECOND=digest(canonical([r[0] for r in plan["second"]])))


class Packed(unittest.TestCase):
    def test_no_partial_hits_or_unreviewed_order(self):
        x = projections()
        with self.assertRaisesRegex(ValueError, "identities"):
            gpu.check_plan(x)
        with synthetic(x):
            gpu.check_plan(x)
            for key, value in (("storage_bytes", 13*2**30), ("eligible_batches", 2062),
                               ("training_hits", 0), ("changed_images", 1), ("eligible_images", 16487)):
                with self.assertRaises(ValueError):
                    gpu.check_plan(dict(x, **{key: value}))
            for i, j, bad in ((1, 0, "a"*64), (1936, 1, 8), (2050, 1, 1), (0, 2, 1), (2000, 2, 1)):
                other = deepcopy(x)
                other["second"][i][j] = bad
                with self.assertRaises(ValueError):
                    gpu.check_plan(other)

    @unittest.skipUnless(os.environ.get("PACKED_SOURCE24"), "Optional archived source-only check")
    def test_built_profile_and_comparison(self):
        src = Path(os.environ["PACKED_SOURCE24"])
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            files = build.assemble(src)
            info = json.loads(files["bundle.json"])
            cpu = fixture(info["files"], digest(files["bundle.json"]))
            cpu["sources"] = [["bps"], ["bn"], ["paper"]]
            stack.enter_context(patch.object(plan, "SOURCES", digest(canonical(cpu["sources"]))))
            (root / "inputs.json").write_bytes(canonical(cpu))
            reviewed = digest(canonical(cpu))
            code = root / "code"
            with self.assertRaises(ValueError):
                build.build(src, code, (root, "d"*64))
            pin = build.build(src, code, (root, reviewed))
            info = packed_run.bundle(code, pin)
            self.assertEqual((info["cpu_bundle"], info["inputs_sha256"]), (cpu["cpu_bundle"], reviewed))
            stack.enter_context(patch.object(sys, "path", [str(code / plan.ROOT), *sys.path]))
            stack.enter_context(patch.dict(sys.modules))
            for name in ("train_inputs", "projection_reuse", "strict_training", "compare_inputs", "compare_reuse"):
                sys.modules.pop(name, None)
            import strict_training as strict
            import compare_reuse

            profile = gpu.profile(info, "test-device")
            self.assertEqual(profile["scripts"], strict.reuse.LEGACY)
            self.assertEqual(profile["runner"], strict.REUSE_SCRIPT)
            self.assertEqual(profile["order"], strict.reuse.ORDER)
            cfg = dict(workspace=":4096:8", strict=True, cudnn_benchmark=False, cudnn_deterministic=True,
                       script=info["files"][plan.ROOT + "strict_training.py"], projections=profile["runner"])

            def receipt(folder, mode, approval):
                proof = strict.receipt(folder, mode, profile, cfg, approval if mode == "reuse" else None)
                (folder / "strict.json").write_bytes(canonical(proof))
                gpu.receipt(folder, mode, info, pin, "test-device", approval, create=True)

            audit = root / "audit"
            audit.mkdir()
            result = dict(projections(), profile=profile)
            stack.enter_context(synthetic(result))
            (audit / "audit.json").write_bytes(canonical(result))
            projection = digest(canonical(result))
            receipt(audit, "audit", projection)
            args = SimpleNamespace(mode="compare", projections=(audit, projection), cpu=root, bundle=pin,
                                   control=root / "control", cached=root / "cached")
            with self.assertRaisesRegex(ValueError, "receipt"):
                gpu.receipt(audit, "audit", info, pin, "test-device", "a"*64)
            for path, mode in ((args.control, "prefetch"), (args.cached, "reuse")):
                path.mkdir()
                training = dict(repository="hasanmdsadadul/PaddleOCR-VL-1.6-Bangla", gpu="NVIDIA L40S",
                                gpu_uuid="test-device", seed=1217, batch=8, epochs=2, steps=3874, lr=.0002,
                                rank=16, examples=15492, trainable=2506752,
                                scripts={k: v for k, v in profile["scripts"].items() if k != "train_inputs.py"},
                                input_pipeline=dict(cpu["prefetch"]["metadata"]),
                                **{k: cpu[k] for k in ("recipe", "base_revision", "torch", "transformers", "sources")})
                timing = dict(phases=cpu["prefetch"]["phases"], order_sha256=profile["order"])
                if mode == "reuse":
                    training["input_pipeline"]["projections"] = dict(script=profile["runner"], audit=projection)
                    timing["projections"] = dict(storage_bytes=gpu.PAYLOAD, hits=2063, training_hits=1937,
                                                 reused_images=16488, live_calls=2063)
                (path / "config.json").write_bytes(canonical(training))
                (path / "adapter.safetensors").write_bytes(b"fixture")
                epochs = [dict(epoch=i, train_nll=.5, dev_nll=dict(bps=.2, bn=.3, paper=.1),
                               targets=355383, paper_targets=256) for i in (1, 2)]
                report = dict(training, input_timing=timing, adapter_sha256=digest(b"fixture"), metrics=epochs,
                              seconds=5., examples_per_second=1., peak_allocated_mib=2., peak_reserved_mib=4.)
                (path / "training.json").write_bytes(canonical(report))
                receipt(path, mode, projection)

            with patch.object(compare_reuse, "same_weights", return_value=True) as compare:
                output = StringIO()
                with redirect_stdout(output):
                    gpu.run(args, info)
                self.assertTrue(json.loads(output.getvalue())["exact_metrics_and_weights"])
                compare.assert_called_once()
                compare.return_value = False
                with self.assertRaisesRegex(ValueError, "adapter bytes"):
                    gpu.run(args, info)
            (args.cached / "adapter.safetensors").write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "strict"):
                gpu.run(args, info)
            (audit / "audit.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                gpu.run(args, info)

    @unittest.skipUnless(os.environ.get("PACKED_SOURCE24") and find_spec("torch") and find_spec("safetensors"),
                         "Optional CPU tensor parity check")
    def test_exact_comparator_rejects_a_single_bit(self):
        import torch
        from safetensors.torch import save_file
        import types

        src = Path(os.environ["PACKED_SOURCE24"])
        name = plan.ROOT + "compare_inputs.py"
        module = types.ModuleType("comparison")
        exec(compile(plan.verified(src / name, build.SOURCE[name]), name, "exec"), module.__dict__)
        meta = dict(base_revision=plan.PARENT, format="ocr-lora-1")
        config = dict(base_revision=plan.PARENT, trainable=2506752)
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            tensor = torch.zeros(2506752, dtype=torch.float32, device="cpu")
            save_file({"synthetic": tensor}, a, metadata=meta)
            save_file({"synthetic": tensor}, b, metadata=meta)
            self.assertTrue(module.same_weights(a, b, config))
            tensor[-1] = -0.
            save_file({"synthetic": tensor}, b, metadata=meta)
            self.assertFalse(module.same_weights(a, b, config))


if __name__ == "__main__":
    unittest.main()
