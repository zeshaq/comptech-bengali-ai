"""CPU-only adversarial validation on invented manifests, reports and readings."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import score_v1_vision as verifier
from score_v1_vision import baseline, runner, study
import test_study as fixtures


VISION = "b" * 64


def training(arm="vision12", model="v1", size="full"):
    report = fixtures.training(arm, model, size)
    if arm == "vision12":
        report["adapter_sha256"] = VISION
    for epoch in report["metrics"]:
        epoch["targets"] = 354671
    return report


class Evidence(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.text = self.root / "paired10-v1-full-train.json"
        self.text.write_text(json.dumps(training("paired10")))
        self.train = self.root / "v1vision41-full-train.json"
        self.train.write_text(json.dumps(training()))
        self.enterContext(patch.multiple(runner, ADAPTER=fixtures.ADAPTER, TRAINING=runner.digest(self.text),
                                         DEVICE=verifier.sha256(fixtures.GPU.encode()).hexdigest()))

    def test_new_recipe_and_old_guard(self):
        verified = verifier.training(self.root, VISION)
        self.assertEqual(verified["training"]["vision"]["trainable"], 3096576)
        self.assertEqual(verified["training"]["text"]["trainable"], 2506752)
        self.assertNotIn(fixtures.GPU, json.dumps(verified))
        with self.assertRaises(ValueError):
            study.training_report("vision12", "v1", "full", self.train, VISION)
        for invalid in (None, "0" * 63, fixtures.ADAPTER, "c" * 64):
            with self.assertRaises(ValueError):
                verifier.training(self.root, invalid)
        with self.assertRaises(ValueError):
            verifier.training(self.root, VISION, controls_only=True)
        with patch.object(verifier, "PREDICT", "a" * 64), self.assertRaises(ValueError):
            verifier.training(self.root, VISION)
        self.text.write_text(self.text.read_text() + " ")
        with self.assertRaises(ValueError):
            verifier.training(self.root, VISION)

    def test_training_tampering(self):
        for path, value in (
            (("sources", 1, 2), study.BN["small"]), (("sources", 2, 2), study.FIELDS),
            (("sources", 0, 4), study.DEV["print"]), (("scripts", "adapter.py"), study.TEXT),
            (("scripts", "train.py"), study.TRAINERS["paired10"]), (("vision_tail",), 1),
            (("vision_tail",), False), (("trainable",), 2506752), (("rank",), 8),
            (("gpu_uuid",), "53cf1464-efbe-4a45-a60a-998b52749357"), (("steps",), 1937),
            (("metrics", 1, "paper_targets"), 256), (("metrics", 0, "targets"), 354671.),
            (("metrics", 1, "dev_nll", "paper"), -1.), (("metrics", 0, "train_nll"), True),
            (("examples_per_second",), 200), (("input_pipeline",), {}), (("extra",), "unsafe")):
            candidate = obj = training()
            for part in path[:-1]:
                obj = obj[part]
            obj[path[-1]] = value
            self.train.write_text(json.dumps(candidate))
            with self.subTest(path=path), self.assertRaises(ValueError):
                verifier.training(self.root, VISION)
        for bad in (training(model="base"), training(size="small")):
            self.train.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                verifier.training(self.root, VISION)
        self.train.write_text('{"vision_tail":true,' + json.dumps(training())[1:])
        with self.assertRaises(ValueError):
            verifier.training(self.root, VISION)

    def write(self, role, name, items, answers):
        path = self.root / (verifier.PREFIX[role] + "-" + name)
        adapter = dict(stock=None, text=fixtures.ADAPTER, vision=VISION)[role]
        with patch.dict(study.bench.MODELS, base=study.bench.MODELS["v1"]):
            info = fixtures.write_run(path, items, answers, adapter=adapter)
        info["timestamp"] = "2026-12-17T00:00:00+00:00"
        (path / "summary.json").write_text(json.dumps(info))
        return path

    def test_inference_checks(self):
        items = [dict(id="item", image_sha256="hashed", writer=1)]
        path = self.write("vision", "bn", items, ["text"])
        stamps = verifier.file_hashes(path)
        verifier.inference(path, items, VISION, stamps)
        for wrong in (None, fixtures.ADAPTER):
            with self.assertRaises(ValueError):
                verifier.inference(path, items, wrong, stamps)
        report = path / "summary.json"
        raw = json.loads(report.read_bytes())
        for mutation in (dict(seed=42.), dict(batch_size=4), dict(extra=1), dict(adapter_sha256=fixtures.ADAPTER),
                         dict(gpu_uuid="53cf1464-efbe-4a45-a60a-998b52749357"), dict(timestamp="2026-12-17"),
                         dict(decode=dict(study.bench.DECODE, do_sample=0))):
            report.write_text(json.dumps(dict(raw, **mutation)))
            with self.assertRaises(ValueError):
                verifier.inference(path, items, VISION, verifier.file_hashes(path))
        report.write_text(json.dumps(raw) + "\n")
        with self.assertRaises(ValueError):
            verifier.inference(path, items, VISION, stamps)
        pred = path / "predictions.jsonl"
        pred.write_text(json.dumps(dict(json.loads(pred.read_bytes()), writer=True)))
        with self.assertRaises(ValueError):
            verifier.inference(path, items, VISION, verifier.file_hashes(path))

    def grid(self):
        def item(number, **kw):
            return dict(id=str(number), image_sha256="PRIVATE-HASH", **kw)
        words = ["A"] * 23 + ["B"] * 31 + ["C"] * 445
        records = dict(bn=[item(i, ref=t, writer=f"PRIVATE-WRITER-{i % 4}") for i, t in enumerate(words)],
                       bps=[item(0, ref="০৩", writer="PRIVATE-SHEET")],
                       paper=[item(0, split="negative", ref="")],
                       print=[item(0, split="dev", ref="PRIVATE-VALUE ০৩")])
        contrast = [item(i) for i in range(4)]
        fields = [("frame", "PRIVATE-VALUE", mode) for mode in study.field_contrast.MODES]
        self.enterContext(patch.object(study, "manifest", side_effect=lambda items, pin: items))
        self.enterContext(patch.object(study, "wording_pools", return_value=dict(small={"A"}, full={"A", "B"})))
        self.enterContext(patch.object(study, "matched_fields", return_value=(contrast, fields)))
        self.enterContext(patch.object(verifier.paired, "SIZES", dict(bn=499, bps=1, print=1, paper=1, contrast=4)))
        history = {}
        for role in verifier.PREFIX:
            for name, items in dict(records, contrast=contrast).items():
                answers = [v.get("ref", "") for v in items]
                if name == "bps":
                    answers = ["03" if role == "stock" else "০৩"]
                elif name == "paper" and role == "text":
                    answers = ["7"]
                elif name == "contrast":
                    answers = ["", "PRIVATE-VALUE", "PRIVATE-VALUE", "" if role == "vision" else "PRIVATE-VALUE"]
                elif name == "print" and role == "vision":
                    answers = ["PRIVATE-VALUE ৩"]
                elif name == "bn" and role == "vision":
                    answers[0] = ""
                path = self.write(role, name, items, answers)
                if role in verifier.QUARTERS:
                    history[f"q{verifier.QUARTERS[role]}-{name}"] = verifier.file_hashes(path)
        endpoints = {k: v["predictions.jsonl"] for k, v in history.items()}
        self.enterContext(patch.object(verifier, "HISTORY", verifier.canonical_sha(history)))
        self.enterContext(patch.object(baseline, "ENDPOINTS", verifier.canonical_sha(endpoints)))
        return dict(records, small=[], full=[])

    def test_all_pairs_and_historical_locks(self):
        manifests = self.grid()
        out = verifier.compare(self.root, manifests, VISION)
        self.assertEqual(set(out["paired"]), {"stock_vs_text", "stock_vs_vision", "text_vs_vision"})
        self.assertEqual(out["paired"]["stock_vs_vision"]["bps"]["events"]["script_only"]["removed"], 1)
        change = out["paired"]["text_vs_vision"]
        self.assertEqual(change["paper"]["events"]["blank_digits"]["removed"], 1)
        self.assertEqual(change["print"]["events"]["dropped_leading_zero"]["added"], 1)
        self.assertEqual(change["bn"]["wording_by_pool"]["small_shared"]["outcomes"]["positive"]["lost"], 1)
        self.assertEqual(sum(v["changed"]["n"] for v in change["bn"]["by_folder"]), 499)
        self.assertEqual(change["contrast"]["matched"]["all_four"]["lost"], 1)
        self.assertIn("sheet_ger_delta_95_pp", change["bps"])
        for forbidden in ("PRIVATE-", "raw_hyp", fixtures.GPU):
            self.assertNotIn(forbidden, json.dumps(out))
        self.train.unlink()
        controls = verifier.compare(self.root, manifests, None, controls_only=True)
        self.assertEqual(controls["paired"]["stock_vs_text"], out["paired"]["stock_vs_text"])
        with patch.object(baseline, "ENDPOINTS", "f"*64), self.assertRaisesRegex(ValueError, "endpoints"):
            verifier.compare(self.root, manifests, None, controls_only=True)
        path = self.root / "verify08-v1-stock-bps/batches.jsonl"
        path.write_text(path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "historical"):
            verifier.compare(self.root, manifests, None, controls_only=True)


if __name__ == "__main__":
    unittest.main()
