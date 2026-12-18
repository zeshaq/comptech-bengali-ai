"""Test the deterministic training wrapper using only synthetic CPU files."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import train_marks as entry


class Training(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        manifest = self.root / "train" / "manifest.jsonl"
        manifest.parent.mkdir()
        manifest.write_text("test input")
        self.start_patch(patch.dict(entry.MANIFESTS, clean=entry.digest(manifest)))
        self.start_patch(patch.dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8"))
        self.args = entry.arguments().parse_args([
            "--model", "v1", "--arm", "clean", "--lab", tmp.name, "--data", tmp.name,
            "--out", str(self.root / "new"), "--fields", "--rehearsal"])
        self.runtime = SimpleNamespace(
            backends=SimpleNamespace(cudnn=SimpleNamespace(benchmark=True, deterministic=False)),
            use_deterministic_algorithms=self.strict,
            are_deterministic_algorithms_enabled=lambda: True,
            is_deterministic_algorithms_warn_only_enabled=lambda: False)
        self.train = SimpleNamespace(torch=self.runtime, BPS=entry.bps("control"), run=self.write)
        self.start_patch(patch.object(entry, "trainer", return_value=self.train))

    def start_patch(self, obj):
        obj.start()
        self.addCleanup(obj.stop)

    def strict(self, enabled, warn_only):
        self.assertIs(enabled, True)
        self.assertIs(warn_only, False)

    def write(self, args):
        self.assertIs(self.args, args)
        self.assertEqual(self.train.BPS, entry.bps(args.arm))
        entry.validate(self.runtime)
        args.out.mkdir()
        path = args.out / "adapter.safetensors"
        path.write_bytes(b"fixture")
        config = dict(gpu_uuid="fixture", seed=1217, batch=8, examples=5105, steps=1278,
                      scripts=entry.SCRIPTS, sources=[self.train.BPS])
        (args.out / "config.json").write_text(json.dumps(config))
        metrics = [dict(targets=91942, paper_targets=256)] * 2
        report = dict(config, metrics=metrics, adapter_sha256=entry.digest(path))
        (args.out / "training.json").write_text(json.dumps(report))

    def test_control_and_clean_are_bound_separately(self):
        for arm in ("clean", "control"):
            with self.subTest(arm=arm), patch.dict(entry.MANIFESTS, {arm: entry.MANIFESTS["clean"]}):
                self.train.BPS = entry.bps("control")
                self.args.arm, self.args.out = arm, self.root / arm
                entry.run(self.args)
                self.assertEqual(self.train.BPS, entry.bps("control"))
                got = json.loads((self.args.out / "marks.json").read_bytes())
                self.assertEqual(got, entry.receipt(arm, entry.digest(self.args.out / "training.json"),
                                                   entry.digest(self.args.out / "adapter.safetensors")))

    def test_wrong_partition_and_wrong_schedule(self):
        for name, value in (("full", True), ("model", "base"), ("arm", "control"),
                            ("fields", False), ("rehearsal", False)):
            with self.subTest(name=name), patch.object(self.args, name, value), self.assertRaises(ValueError):
                entry.run(self.args)
        self.train.BPS = entry.bps("clean")
        with self.assertRaises(ValueError):
            entry.run(self.args)
        self.assertFalse(self.args.out.exists())

    def test_restores_partition_on_training_error(self):
        def crash(args):
            self.assertEqual(self.train.BPS, entry.bps("clean"))
            raise RuntimeError("testing")

        self.train.run = crash
        with self.assertRaises(RuntimeError):
            entry.run(self.args)
        self.assertEqual(self.train.BPS, entry.bps("control"))

    def test_wrong_workspace(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
        with self.assertRaises(ValueError):
            entry.run(self.args)
        self.assertFalse(self.args.out.exists())

    def test_runtime_drift_or_wrong_result_never_creates_receipt(self):
        for kind in ("flags", "weights", "settings", "targets"):
            with self.subTest(kind=kind):
                self.args.out = self.root / kind

                def changed(args):
                    self.write(args)
                    if kind == "flags":
                        self.runtime.backends.cudnn.benchmark = True
                    elif kind == "weights":
                        (args.out / "adapter.safetensors").write_bytes(b"changed")
                    elif kind == "settings":
                        (args.out / "config.json").write_text('{"gpu_uuid":"other"}')
                    else:
                        file = args.out / "training.json"
                        file.write_text(file.read_text().replace("91942", "91941"))

                self.train.run = changed
                with self.assertRaises(ValueError):
                    entry.run(self.args)
                self.assertFalse((self.args.out / "marks.json").exists())


if __name__ == "__main__":
    unittest.main()
