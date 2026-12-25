"""No real Docker, NVIDIA, account, dataset or network access."""
from contextlib import redirect_stdout
import fcntl
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import lab_job as job
else:
    import lab_job as job


GPU = "GPU-12345678-1111-2222-3333-1234567890ab"


class Jobs(unittest.TestCase):
    def setUp(self):
        self.addCleanup(os.umask, os.umask(0o077))
        home = self.enterContext(TemporaryDirectory())
        self.root = Path(home)
        self.lab, self.data, self.out = (self.root / k for k in ("lab", "input data", "output"))
        self.data.mkdir()
        for name in job.INPUTS.values():
            (self.data / name).write_text("{}\n")
        for name in ("deps", *job.MODELS.values()):
            (self.lab / name).mkdir(parents=True)
        self.smi = self.enterContext(patch.object(job.subprocess, "check_output", side_effect=[GPU, ""]))
        self.docker = self.enterContext(patch.object(job.subprocess, "run", side_effect=self.fake_ocr))

    def args(self, kind="ocr", dry=False):
        return SimpleNamespace(lab=self.lab, input=self.data, out=self.out, reserved_gpu=GPU,
                               dry_run=dry, job=kind, model="base", batch_size=1,
                               seed=1217, arm="logical")

    def fake_ocr(self, cmd, **kwargs):
        self.assertEqual(job.show(self.out, False)["status"], "running")
        self.assertTrue(kwargs["check"])
        self.assertEqual(cmd[cmd.index("--network")+1], "none")
        self.assertIn("--pull=never", cmd)
        self.assertIn("--read-only", cmd)
        self.assertIn(job.IMAGE, cmd)
        self.assertEqual(cmd[cmd.index("--gpus")+1], "device=" + GPU)
        self.assertEqual([x for x in cmd if x.endswith(":rw")], [str(self.out / "artifacts")+":/out:rw"])
        self.assertFalse(any(job.MODELS["v1"] in x for x in cmd))
        with (self.lab / (GPU+".lock")).open("a") as lock, self.assertRaises(BlockingIOError):
            fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
        run = self.out / "artifacts/run"
        run.mkdir()
        (run / "predictions.jsonl").write_text('{"hyp":"private-marker"}\n')
        (run / "batches.jsonl").write_text('{"n":1}\n')
        report = dict(n=1, batches=1, empty=0, truncated=0, seconds=.2, images_per_second=5,
                      peak_reserved_mib=4000, script_sha256=job.digest(self.out / "code/bench_ocr.py"))
        (run / "summary.json").write_text(json.dumps(report))

    def test_receipt_reuse_and_tamper(self):
        state = job.run(self.args())
        self.assertEqual(self.out.stat().st_mode & 0o777, 0o700)
        self.assertEqual(job.show(self.out, True), state)
        args = ["lab_job.py", "show", str(self.out), "--verify"]
        with patch.object(sys, "argv", args), redirect_stdout(StringIO()) as output:
            job.main()
        self.assertEqual(json.loads(output.getvalue())["status"], "complete")
        self.assertNotIn("private-marker", json.dumps(state))
        self.assertNotIn(GPU, output.getvalue())
        with self.assertRaises(FileExistsError):
            job.run(self.args())
        self.docker.assert_called_once()
        (self.out / "artifacts/run/predictions.jsonl").write_text('{"hyp":"changed"}\n')
        with self.assertRaises(ValueError):
            job.show(self.out, True)

    def test_plans(self):
        for name in job.SOURCES:
            self.out = self.root / name
            state = job.run(self.args(name, True))
            self.assertEqual(state["status"], "planned")
            self.assertEqual(set(state["sources"]), set(job.SOURCES[name][1:]))
            with self.assertRaises(ValueError):
                job.show(self.out, True)
        self.docker.assert_not_called()
        self.smi.assert_not_called()

    def test_busy_or_wrong_card(self):
        for i, answer in enumerate(([GPU, "1234"], ["wrong"])):
            self.out = self.root / str(i)
            self.smi.side_effect = answer
            with self.assertRaises(RuntimeError):
                job.run(self.args())
            self.assertEqual(job.show(self.out, False)["status"], "failed")
        self.docker.assert_not_called()

    def test_lock_contention(self):
        with (self.lab / (GPU+".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                job.run(self.args())
        self.smi.assert_not_called()
        self.docker.assert_not_called()

    def test_reject_partial_success(self):
        def partial(*args, **kw):
            self.fake_ocr(*args, **kw)
            (self.out / "artifacts/run/batches.jsonl").write_text("")
        self.docker.side_effect = partial
        with self.assertRaises(ValueError):
            job.run(self.args())
        self.assertEqual(job.show(self.out, False)["status"], "failed")

    def test_nonzero_exit(self):
        self.docker.side_effect = subprocess.CalledProcessError(1, ["private-marker"])
        with self.assertRaises(subprocess.CalledProcessError):
            job.run(self.args())
        self.assertNotIn("private-marker", (self.out / "receipt.json").read_text())
        with self.assertRaises(ValueError):
            job.show(self.out, True)

    def test_checkpoint_and_source_binding(self):
        for kind, weight in [("train-lines", "lines.safetensors"), ("train-print", "printed.safetensors")]:
            folder = self.root / kind
            folder.mkdir()
            (folder / weight).write_bytes(b"weights")
            (folder / "config.json").write_text("{}")
            digest = job.digest(folder / weight)
            sources = {name: "a"*64 for name in job.SOURCES[kind][1:]}
            info = dict(n=1, steps=2, seconds=1, lines_per_second=3, peak_reserved=1,
                        epochs=1, fit_seconds=1, total_seconds=2, peak_reserved_mib=1,
                        trainer="a"*64, scripts=sources, weights=digest, model_sha256=digest)
            (folder / "training.json").write_text(json.dumps(info))
            self.assertEqual(job.collect(folder, kind, sources)["sha256"][weight], digest)
            sources[job.SOURCES[kind][1]] = "b"*64
            with self.assertRaises(ValueError):
                job.collect(folder, kind, sources)
            (folder / weight).write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "Checkpoint"):
                job.collect(folder, kind, sources)

    def test_outside_repo_and_input(self):
        for path in (self.data, self.lab / "deps", self.lab / job.MODELS["base"]):
            a = self.args()
            a.out = path / "forbidden"
            with self.assertRaises(ValueError):
                job.run(a)
            self.assertFalse(a.out.exists())
        (self.root / ".git").touch()
        with self.assertRaises(ValueError):
            job.run(self.args())
        self.assertFalse(self.out.exists())
        self.docker.assert_not_called()

    def test_input_change(self):
        def changed(*args, **kw):
            self.fake_ocr(*args, **kw)
            (self.data / "manifest.jsonl").write_text("{}\n{}\n")
        self.docker.side_effect = changed
        with self.assertRaisesRegex(ValueError, "manifest changed"):
            job.run(self.args())
        self.assertEqual(job.show(self.out, False)["status"], "failed")

    def test_retry_prelaunch_once(self):
        first = self.out
        with patch.object(job, "check_idle", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                job.run(self.args())
        self.out = self.root / "retry"
        a = self.args()
        a.retry_from = first
        a.batch_size = 2
        with self.assertRaises(ValueError):
            job.run(a)
        a.batch_size = 1
        result = job.run(a)
        self.assertEqual(result["validation"], "verified")
        self.assertEqual(result["schema"], 1)
        self.assertEqual(job.show(self.out, True, self.data), result)
        a.out = self.root / "duplicate"
        with self.assertRaises(FileExistsError):
            job.run(a)
        (self.data / "manifest.jsonl").write_text("changed")
        with self.assertRaises(ValueError):
            job.show(self.out, True, self.data)
        self.docker.assert_called_once()

    def test_interrupted_after_launch_cannot_retry(self):
        self.docker.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            job.run(self.args())
        a = self.args()
        a.retry_from = self.out
        a.out = self.root / "retry"
        with self.assertRaises(ValueError):
            job.run(a)
        self.docker.assert_called_once()

    def test_stale_lock_marker(self):
        (self.lab / (GPU + ".lock")).write_text("unresolved")
        with self.assertRaises(RuntimeError):
            job.run(self.args())
        self.docker.assert_not_called()

    def test_failed_plan_cannot_become_live_retry(self):
        with patch.object(job, "command", side_effect=ValueError):
            with self.assertRaises(ValueError):
                job.run(self.args(dry=True))
        a = self.args()
        a.retry_from = self.out
        a.out = self.root / "live"
        with self.assertRaises(ValueError):
            job.run(a)
        self.smi.assert_not_called()
        self.docker.assert_not_called()

    def test_legacy_and_incompatible_schema(self):
        result = job.run(self.args())
        result["schema"] = 99
        job.publish(self.out, result)
        with self.assertRaises(ValueError):
            job.show(self.out, True)
        for key in ("schema", "launched", "validation", "dry_run"):
            result.pop(key, None)
        job.publish(self.out, result)
        self.assertEqual(job.show(self.out, True), result)
