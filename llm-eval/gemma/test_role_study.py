from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest

import role_study as study
from receipt_run import canonical, digest


def lengths():
    # Bounds and total from the offline tokenizer-only preflight.
    return [181, 440, 256]+[333]*765


def rows():
    return [dict(key=i, tokens=1+i%64, stopped=True, text="{}") for i in range(768)]


class RoleStudyTests(unittest.TestCase):
    def test_bind_all_views(self):
        self.assertEqual(len(study.run.sources()), 6)
        self.assertEqual(study.run.rules()["rows"], 768)
        x = rows()
        streams, stats = study.split(x, lengths(), [1.]*192)
        self.assertEqual(sum(v["input_tokens"] for v in stats.values()), 255622)
        self.assertEqual(sum(v["output_tokens"] for v in stats.values()), sum(r["tokens"] for r in x))
        self.assertEqual([streams[m][4]["key"] for m in study.prompts.CONDITIONS], [20, 12, 16])
        for bad in (dict(stopped=False), dict(stopped=0), dict(tokens=0), dict(key=True), dict(text=1)):
            with self.assertRaises(ValueError):
                study.split([dict(x[0], **bad)] + x[1:], lengths(), [1.]*192)
        with self.assertRaises(ValueError):
            study.split(x, lengths(), [float("nan")]*192)

    def test_replay_bound_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            now = datetime.now(timezone.utc)
            after = now-timedelta(minutes=1)
            cfg = dict(checkpoint="base", snapshot=study.run.runner.snapshot.CHECKPOINTS["base"],
                       inputs_sha256=study.INPUTS, scripts=study.run.sources(), rules=study.run.rules(),
                       environment=study.run.runner.ENV, software=study.SOFTWARE, prompts_sha256=study.TEXTS,
                       input_ids_sha256=study.ENCODED, timestamp=now.isoformat(), gpu=["a", "b"],
                       prompt_tokens=lengths())
            answers = b"".join(map(canonical, rows()))
            report = dict(cfg, answers_sha256=digest(answers), ended=(now+timedelta(seconds=210)).isoformat(),
                          load_seconds=8., warmup_seconds=2., batch_seconds=[1.]*192)
            (root/"config.json").write_bytes(canonical(cfg))
            (root/"summary.json").write_bytes(canonical(report))
            (root/"answers.jsonl").write_bytes(answers)
            (root/"image").write_text(study.IMAGE)
            (root/"inventory.csv").write_text("columns\n"+"".join(
                f"GPU-{gpu}, NVIDIA L40S, driver, 46068 MiB, 45458 MiB\n" for gpu in cfg["gpu"]))
            (root/"gpu.csv").write_text("".join(
                f"time, GPU-{gpu}, 4013, 41445, 70, 100.2\n" for gpu in cfg["gpu"]*2))
            _, proof, _, _ = study.verify(root, "base", after)
            self.assertEqual(proof["devices"][0]["minimum_free_mib"], 41445)
            for model, cutoff in (("bangla", after), ("base", now)):
                with self.assertRaises(ValueError):
                    study.verify(root, model, cutoff)
            (root/"answers.jsonl").write_bytes(answers[:-1])
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                study.verify(root, "base", after)
