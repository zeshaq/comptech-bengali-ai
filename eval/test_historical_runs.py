"""Fail closed on stale or reordered private comparisons. Use invented metadata only."""
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import historical_runs as trial


class RunLockTests(unittest.TestCase):
    def setUp(self):
        self.tag = "paired10-v1-full"
        self.key = "a" * 64
        self.lock = dict(adapters={self.tag: dict(adapter_sha256=self.key)})
        snapshot = trial.bench.MODELS["v1"]
        self.after = datetime(2026, 12, 17, tzinfo=timezone.utc)
        self.info = dict(repo=snapshot.repo, revision=snapshot.revision, adapter_sha256=self.key,
                         timestamp="2026-12-17T10:30:00+00:00")

    def test_time_and_parent(self):
        stamp = trial.arm(self.tag, self.info, self.lock, self.after)
        with self.assertRaises(ValueError):
            trial.arm(self.tag, self.info, self.lock, stamp)
        with self.assertRaises(ValueError):
            trial.arm("v1", self.info, self.lock, self.after)
        for fields in (dict(adapter_sha256="b"*64), dict(revision="other"), dict(repo="other"),
                       dict(timestamp="2026-12-17T10:30:00")):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                trial.arm(self.tag, dict(self.info, **fields), self.lock, self.after)
        self.info.pop("adapter_sha256")
        self.assertEqual(trial.arm("v1", self.info, self.lock, self.after), stamp)
        with self.assertRaises(ValueError):
            trial.arm(self.tag, self.info, self.lock, self.after)

    def test_private_files_and_exclusive_lock(self):
        with TemporaryDirectory() as temp:
            d = Path(temp)
            (d / ".git").mkdir()
            lock = d / "pins"
            with self.assertRaises(ValueError):
                trial.create(lock, self.lock)
            (d / ".git").rmdir()
            trial.create(lock, self.lock)
            self.assertFalse(lock.stat().st_mode & 0o077)
            self.assertEqual(json.loads(lock.read_bytes())["adapters"], self.lock["adapters"])
            with self.assertRaises(FileExistsError):
                trial.create(lock, self.lock)

    def test_only_expected_weight_and_report(self):
        with TemporaryDirectory() as temp:
            adapter = Path(temp) / self.tag
            adapter.mkdir()
            report = adapter / "training.json"
            report.write_bytes(b"{}")
            checkpoint = adapter / "adapter.safetensors"
            checkpoint.write_bytes(b"example")
            checksum = trial.cpu.digest(checkpoint)
            with patch.object(trial.study, "training_report", return_value=dict(report_sha256=self.key)) as read:
                result = trial.evidence(Path(temp), self.tag)
                read.assert_called_once_with("paired10", "v1", "full", report, checksum)
                self.assertEqual(result, dict(adapter_sha256=checksum, training_sha256=self.key))
                (adapter / "unexpected").touch()
                with self.assertRaises(ValueError):
                    trial.evidence(Path(temp), self.tag)

    def test_docker_is_offline_and_sees_only_blind_data(self):
        model = trial.bench.MODELS["v1"].repo.split("/")[1]
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for item in ("code", "inputs", "models/" + model, "adapters/" + self.tag):
                (root / item).mkdir(parents=True)
            args = (root / "code", root / "inputs", root / "models", root / "adapters")
            with patch.object(trial.subprocess, "run") as proc:
                proc.return_value.returncode = 0
                trial.run_one(self.tag, *args, root / "first")
                cmd = proc.call_args.args[0]
                self.assertIn("--read-only", cmd)
                self.assertIn("NVIDIA_VISIBLE_DEVICES=void", cmd)
                self.assertIn(trial.IMAGE, cmd)
                self.assertEqual(cmd[cmd.index("--network")+1], "none")
                self.assertEqual(cmd[cmd.index("--log-driver")+1], "none")
                binds = [cmd[i+1].split(":")[1:] for i, x in enumerate(cmd) if x == "-v"]
                self.assertEqual(binds, [["/lab/" + model, "ro"], ["/code", "ro"], ["/data", "ro"],
                                         ["/out", "rw"], ["/adapter", "ro"]])
                with self.assertRaises(FileExistsError):
                    trial.run_one(self.tag, *args, root / "first")
                (root / ".git").mkdir()
                with self.assertRaises(ValueError):
                    trial.run_one(self.tag, *args, root / "second")
                self.assertEqual(proc.call_count, 1)

    def test_jpeg_comment_or_trailer_rejected(self):
        import historical_lines
        from PIL import Image
        with TemporaryDirectory() as temp:
            path = Path(temp) / "sample.jpg"
            Image.new("RGB", (16, 16)).save(path)
            historical_lines._image(path)
            data = path.read_bytes()
            for changed in (data[:2] + b"\xff\xfe\x00\x05abc" + data[2:], data + b"extra"):
                path.write_bytes(changed)
                with self.assertRaises(ValueError):
                    historical_lines._image(path)


if __name__ == "__main__":
    unittest.main()
