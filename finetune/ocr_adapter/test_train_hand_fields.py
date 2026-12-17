"""Exercise the training entry and scoring bridge with temporary synthetic data on CPU."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import score_hand_fields as score
import study
from test_study import training, write_run
import train_hand_fields as entry


class Training(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "paper/train/manifest.jsonl"
        self.manifest.parent.mkdir(parents=True)
        self.manifest.write_text("synthetic")
        self.args = entry.arguments().parse_args([
            "--lab", tmp.name, "--data", tmp.name, "--out", str(self.root / "result"),
            "--model", "v1", "--fields", "--rehearsal"])
        self.out = self.args.out
        self.trainer = SimpleNamespace(FIELD_SHA=entry.PRINTED, run=self.fake_train)

    def fake_train(self, args):
        self.assertIs(args, self.args)
        self.assertEqual(self.trainer.FIELD_SHA, entry.HAND)
        args.out.mkdir()
        path = args.out / "adapter.safetensors"
        path.write_bytes(b"synthetic adapter")
        report = training("fields11", "v1", "full" if args.full else "small")
        report["sources"][2][2] = self.trainer.FIELD_SHA
        report["adapter_sha256"] = entry.digest(path)
        (args.out / "training.json").write_text(json.dumps(report))

    def run_fake(self):
        digest = entry.digest

        def fake_digest(path):
            return entry.HAND if path == self.manifest else digest(path)

        with (patch.object(entry, "trainer", return_value=self.trainer),
              patch.object(entry, "digest", fake_digest), redirect_stdout(StringIO())):
            entry.run(self.args)

    def test_all_source_paths_and_module_identity(self):
        folder = self.root / "finetune/ocr_adapter"
        folder.mkdir(parents=True)
        (self.root / "scripts").mkdir()
        paths = [folder / "train.py", folder / "adapter.py", self.root / "scripts/bench_ocr.py"]
        for p in paths:
            p.write_text(p.name)
        hashes = {p.name: entry.digest(p) for p in paths}
        train, adapter, bench = [SimpleNamespace(__file__=str(p)) for p in paths]
        train.adapter, train.bench, train.FIELD_SHA = adapter, bench, entry.PRINTED
        with (patch.dict(sys.modules, {"train": train}), patch.object(entry, "SCRIPTS", hashes),
              patch.object(entry, "__file__", str(folder / "train_hand_fields.py"))):
            self.assertIs(entry.trainer(), train)
            for path in paths:
                path.write_text("tampered")
                with self.assertRaisesRegex(ValueError, "frozen trainer"):
                    entry.trainer()
                path.write_text(path.name)
            bench.__file__ = str(self.root / "other.py")
            with self.assertRaisesRegex(ValueError, "imported"):
                entry.trainer()

    def test_wrong_source_flags_or_manifest_fail_before_training(self):
        with patch.object(entry, "trainer") as load:
            for field, value in (("model", "base"), ("fields", False), ("rehearsal", False)):
                with patch.object(self.args, field, value), self.assertRaisesRegex(ValueError, "requires"):
                    entry.run(self.args)
            with self.assertRaisesRegex(ValueError, "manifest"):
                entry.run(self.args)
            load.assert_not_called()

    def test_restore_on_exception_and_no_receipt(self):
        def fail(args):
            self.assertEqual(self.trainer.FIELD_SHA, entry.HAND)
            raise RuntimeError("synthetic failure")
        self.trainer.run = fail
        with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
            self.run_fake()
        self.assertEqual(self.trainer.FIELD_SHA, entry.PRINTED)
        self.assertFalse((self.out / "hand_fields.json").exists())

    def test_hold_original_verifier_fixed_and_reject_crossed_evidence(self):
        self.args.full = True
        self.run_fake()
        path = self.out / "training.json"
        adapter = entry.digest(self.out / "adapter.safetensors")
        stage = score.verifier()
        self.assertEqual(stage.training_report("fields11", "v1", "full", path, adapter)["steps"], 3874)
        self.assertEqual(self.trainer.FIELD_SHA, entry.PRINTED)
        self.assertEqual(study.FIELDS, entry.PRINTED)
        with self.assertRaisesRegex(ValueError, "sources"):
            study.training_report("fields11", "v1", "full", path, adapter)
        for size, sha in (("small", adapter), ("full", "f" * 64)):
            with self.assertRaisesRegex(ValueError, "receipt"):
                score.verify(size, {}, {}, training=path, adapter_sha256=sha)
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with self.assertRaisesRegex(ValueError, "receipt"):
            score.verify("full", {}, {}, training=path, adapter_sha256=adapter)
        path.write_bytes(original)
        receipt = self.out / "hand_fields.json"
        receipt.write_text(receipt.read_text().replace(entry.HAND, entry.PRINTED))
        with self.assertRaisesRegex(ValueError, "receipt"):
            score.verify("full", {}, {}, training=path, adapter_sha256=adapter)
        with patch.object(score, "TRAIN_ENTRY", "0" * 64), self.assertRaisesRegex(ValueError, "verifier"):
            score.verifier()

    def test_five_synthetic_runs_use_the_unchanged_comparison(self):
        self.run_fake()
        adapter = entry.digest(self.out / "adapter.safetensors")
        stage = score.verifier()
        bn = [dict(id=str(i), writer=str(i % 4), ref=s)
              for i, s in enumerate(["a"] * 23 + ["b"] * 31 + ["c"] * 445)]
        refs = dict(bn=bn, bps=[dict(id="d", ref="d", writer="2")],
                    paper=[dict(id="n", ref="", split="negative")],
                    print=[dict(id="p", ref="০৩", split="dev")])
        labels = [("rule", "x", mode) for mode in ("blank", "normal", "faint", "small")]
        contrast = [dict(id=mode) for _, _, mode in labels]
        runs = {k: self.root / k for k in (*refs, "contrast")}
        with patch.dict(study.bench.MODELS, {"base": study.bench.MODELS["v1"]}):
            for key, rows in refs.items():
                write_run(runs[key], rows, [r["ref"] for r in rows], adapter=adapter)
            write_run(runs["contrast"], contrast, ["", "x", "", "y"], adapter=adapter)
        with (patch.object(score, "verifier", return_value=stage),
              patch.object(stage, "manifest", side_effect=lambda rows, _: rows),
              patch.object(stage, "wording_pools", return_value={"small": {"a"}, "full": {"a", "b"}}),
              patch.object(stage, "matched_fields", return_value=(contrast, labels))):
            result = score.verify("small", runs, dict(refs, small="", full=""),
                                  training=self.out / "training.json", adapter_sha256=adapter)
        self.assertEqual(result["study"], "hand-fields20")
        self.assertEqual(result["training"]["steps"], 1278)
        self.assertEqual(result["training"]["sources"][2][2], entry.HAND)
        self.assertEqual(result["hand_fields"]["training_sha256"], result["training"]["report_sha256"])
        self.assertEqual(result["contrast"]["paired"]["faint_lost_to_empty"], 1)
        self.assertEqual(result["bn"]["exact"], 499)


if __name__ == "__main__":
    unittest.main()
