"""Data-free schedule, provenance and bundle checks."""
import copy
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import packed_build as build
import packed_run
import packed_schedule as plan


def fixture(files, bundle):
    phases = {k: dict(images=n, batches=m, encoder_threads=4, peak_batch_bytes=1024)
              for k, n, m in (("train", 30984, 3874), ("dev", 1992, 252))}
    result = dict(cpu_bundle=bundle, seconds=4, recipe=plan.identity(), sources=["synthetic"],
                  trainer_sha256=files[plan.ROOT + "train.py"], base_revision=plan.PARENT,
                  torch="2.8.0+cu128", transformers="5.14.1")
    for mode in ("serial", "prefetch"):
        meta = dict(script_sha256=files[plan.ROOT + "train_inputs.py"], recipe=plan.identity(), mode=mode,
                    torch_threads=4, omp_threads="4")
        result[mode] = dict(metadata=meta, order_sha256="1"*64, tensors_sha256="2"*64,
                            phases=copy.deepcopy(phases))
    return result


class Schedule(unittest.TestCase):
    def test_same_first_then_intact_blocks(self):
        old = random.Random(1217)
        new = random.Random(1217)
        before = list(range(15492))
        rows = before.copy()
        old.shuffle(before)
        plan.shuffle(rows, new, 0)
        self.assertEqual(rows, before)
        blocks = [before[i:i+8] for i in range(0, len(rows) - 4, 8)]
        old.shuffle(blocks)
        plan.shuffle(rows, new, 1)
        self.assertEqual(rows, [n for group in blocks for n in group] + before[-4:])
        self.assertEqual(sorted(rows), list(range(len(rows))))
        for state, epoch in ((0, 1), (1, 2)):
            with self.assertRaises(ValueError):
                plan.shuffle(rows, random.Random(state), epoch)
        with self.assertRaises(ValueError):
            plan.shuffle(rows[:-1], new, 0)

    def test_cpu_guard(self):
        files = {plan.ROOT + name: "a" * 64 for name in ("train.py", "train_inputs.py")}
        bundle = "c"*64
        audit = fixture(files, bundle)
        with patch.object(plan, "SOURCES", plan.digest(plan.canonical(audit["sources"]))):
            self.assertEqual(plan.check_inputs(audit, bundle, files), "1"*64)
            for path, bad in (("serial.tensors_sha256", "b"*64), ("prefetch.order_sha256", "0"*64),
                              ("recipe.helper_sha256", "3"*64), ("seconds", 0), ("sources", []),
                              ("prefetch.phases.dev.images", 996), ("serial.phases.train.batches", 1),
                              ("cpu_bundle", "0"*64), ("trainer_sha256", "0"*64), ("base_revision", "a"*40),
                              ("serial.metadata.omp_threads", "8")):
                other = copy.deepcopy(audit)
                *parents, last = path.split(".")
                node = other
                for key in parents:
                    node = node[key]
                node[last] = bad
                with self.assertRaises(ValueError, msg=path):
                    plan.check_inputs(other, bundle, files)
            for mode in ("serial", "prefetch"):
                audit[mode]["order_sha256"] = plan.ORIGINAL_ORDER
            with self.assertRaisesRegex(ValueError, "historical"):
                plan.check_inputs(audit, bundle, files)

    def test_patch_is_unique(self):
        for body in (b"", b"foo\n", b"foo foo\n"):
            with self.assertRaises(ValueError):
                build.patch(body, [("foo", "bar")])
        raw = b'foo\nif __name__ == "__main__":\n    old()\n'
        self.assertNotIn(b"old()", build.patch(raw, [("foo", "bar")]))
        self.assertIn(b"bar", build.patch(raw, [("foo", "bar")]))

    @unittest.skipUnless(os.environ.get("PACKED_SOURCE24"), "Optional archived source-only check")
    def test_archived_cpu_bundle(self):
        src = Path(os.environ["PACKED_SOURCE24"])
        with TemporaryDirectory() as t:
            root = Path(t)
            folder = root / "cpu"
            pin = build.build(src, folder)
            info = packed_run.bundle(folder, pin)
            self.assertEqual(info["stage"], "cpu")
            self.assertEqual(pin, build.build(src, root / "repeat"))
            with self.assertRaises(ValueError):
                build.build(src, folder)
            with self.assertRaises(ValueError):
                packed_run.bundle(folder, "f"*64)
            extra = folder / "trace"
            extra.touch()
            with self.assertRaisesRegex(ValueError, "Unexpected bundle"):
                packed_run.bundle(folder, pin)
            extra.unlink()
            target = folder / plan.ROOT / "train.py"
            target.chmod(0o600)
            target.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "digest"):
                packed_run.bundle(folder, pin)
            with patch.dict(build.SOURCE, {plan.ROOT + "train.py": "e"*64}), self.assertRaises(ValueError):
                build.assemble(src)


if __name__ == "__main__":
    unittest.main()
