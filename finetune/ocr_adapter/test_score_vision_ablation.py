"""Invented four-cell branch evidence. No lab records, GPU or model imports."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import score_vision_ablation as score
import study
import test_study as fixtures
import test_vision_ablation as synthetic
import vision_ablation as ab


def restore_receipt(folder, summary, evidence):
    (folder / "branch-summary.json").write_text(json.dumps(summary))
    files = {name: study.digest(folder / name) for name in ("branch-summary.json", "batches.jsonl", "predictions.jsonl")}
    (folder / "branch.json").write_bytes(ab.pack(dict(files=files, weights=evidence)))
    return files


def trial(folder, branch, split, items, texts):
    model, adapter, torch = synthetic.installation()
    evidence = ab.merge(model, None, branch, adapter, torch)
    summary = fixtures.write_run(folder, items, texts, adapter=ab.ADAPTER)
    (folder / "summary.json").unlink()
    summary.update(timestamp="2026-12-17T14:00:00+00:00",
                   vision_ablation=ab.profile(branch, split, score.LOCK, evidence))
    files = restore_receipt(folder, summary, evidence)
    return summary, evidence, files


def pin(items):
    return len(items), "synthetic", ab.digest(json.dumps(items, sort_keys=True).encode())


class BranchEvidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(ab, "DEVICE", ab.digest(fixtures.GPU.encode())))
        self.enterContext(patch.dict(ab.SPLITS))

    def test_reject_changed_runtime_or_identity_even_with_new_receipt(self):
        items = [dict(id="invented", image_sha256="x", ref="a")]
        ab.SPLITS["bn"] = pin(items)
        summary, evidence, _ = trial(self.root, "text", "bn", items, ["b"])

        def check():
            return score.inference(self.root, items, "text", "bn")

        self.assertEqual(check()[1][0]["raw_hyp"], "b")
        for key, value in (("batch_size", 1), ("adapter_sha256", "a"*64), ("extra", True),
                           ("gpu_uuid", "11111111-2222-3333-4444-555555555555")):
            restore_receipt(self.root, dict(summary, **{key: value}), evidence)
            with self.assertRaises(ValueError):
                check()
        for key, value in (("attention_dropout", .1), ("training_modules", 1), ("eval_only", 1),
                           ("branch", "full"), ("device", "cuda:1"), ("lock_sha256", "f"*64)):
            invalid = deepcopy(summary)
            invalid["vision_ablation"][key] = value
            restore_receipt(self.root, invalid, evidence)
            with self.assertRaises(ValueError):
                check()
        restore_receipt(self.root, summary, evidence)
        (self.root / "predictions.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "receipt"):
            check()

    def test_wrong_or_missing_weights_and_cross_run_consistency(self):
        items = [dict(id="x", image_sha256="x", ref="a")]
        ab.SPLITS["bn"] = pin(items)
        summary, weights, _ = trial(self.root, "visual", "bn", items, ["a"])
        report, _ = score.inference(self.root, items, "visual", "bn")
        bad = deepcopy(report)
        bad["weights"]["text"]["joint"] = "c"*64
        with self.assertRaises(ValueError):
            score.consistent(dict(visual=dict(a=report, b=bad)))
        first = next(iter(weights))
        weights[first]["applied"] = weights[first]["joint"]
        for missing in (False, True):
            if missing:
                del weights[first]
            restore_receipt(self.root, summary, weights)
            with self.assertRaises(ValueError):
                score.inference(self.root, items, "visual", "bn")

    def test_signed_interactions_and_untouched_denominators(self):
        from collections import Counter
        for vector, result in [([0, 0, 0, 1], 1), ([0, 1, 1, 0], -2), ([1, 0, 0, 1], 2), ([4, 3, 2, 1], 0)]:
            c = Counter()
            score.factorial(c, vector, binary=max(vector) == 1)
            self.assertEqual(c["interaction"], result)
            self.assertEqual(c["visual_given_text"]-c["visual_given_none"], result)
            self.assertEqual(c["text_given_visual"]-c["text_given_none"], result)
            self.assertEqual(c["n"], 1)

    def test_complete_twenty_runs_and_withhold_changed_endpoint(self):
        def item(i, text, **extra):
            return dict(id=str(i), image_sha256="private-id", ref=text, **extra)
        bn = [item(i, t, writer=str(i%4)) for i, t in enumerate(["A"]*23 + ["B"]*31 + ["C"]*445)]
        fields = [("frame", "synthetic-only", mode) for mode in ("blank", "normal", "faint", "small")]
        items = dict(bn=bn, bps=[item(0, "০১", writer="sheet")], print=[item(0, "P", split="dev")],
                     paper=[item(0, "", split="negative")],
                     contrast=[dict(id=m, image_sha256="private-id") for _, _, m in fields])
        self.enterContext(patch.object(study, "manifest", side_effect=lambda data, _: data))
        self.enterContext(patch.object(study, "wording_pools", return_value=dict(small={"A"}, full={"A", "B"})))
        self.enterContext(patch.object(study, "matched_fields", return_value=(items["contrast"], fields)))
        historical = {"none": {}, "full": {}}
        for name, records in items.items():
            ab.SPLITS[name] = pin(records)
            for branch in score.ROLES:
                if name == "contrast":
                    texts = ["", "synthetic-only", "synthetic-only" if branch == "full" else "", "synthetic-only"]
                elif name == "bps":
                    texts = [dict(none="১", text="01", visual="", full="০১")[branch]]
                else:
                    texts = [r["ref"] for r in records]
                path = self.root / f"branch36-{branch}-{name}"
                summary, _, files = trial(path, branch, name, records, texts)
                if branch in historical:
                    historical[branch][name] = dict(gpu_uuid_sha256=ab.DEVICE,
                                                     predictions_sha256=files["predictions.jsonl"],
                                                     **{k: summary[k] for k in score.TIMING})
        self.enterContext(patch.object(score, "preflight", side_effect=lambda *_: dict(historical=historical)))
        paths = dict(items, small=[], full=[])
        report = score.compare(self.root, paths, score.LOCK)
        self.assertTrue(report["eligible"])
        self.assertEqual(len(report["paired"]), 6)
        self.assertEqual(report["interactions"]["bps"]["all"]["exact"]["pattern_0001"], 1)
        self.assertEqual(report["interactions"]["bps"]["all"]["exact"]["interaction"], 1)
        self.assertEqual(report["interactions"]["contrast"]["all"]["all_four_correct"]["interaction"], 1)
        self.assertEqual(report["paired"]["text_vs_full"]["bps"]["events"]["script_only"]["removed"], 1)
        for token in (fixtures.GPU, "synthetic-only", "private-id", '"sheet"', "raw_hyp"):
            self.assertNotIn(token, json.dumps(report, allow_nan=False))
        historical["none"]["print"]["predictions_sha256"] = "e"*64
        historical["full"]["print"]["seconds"] += 2.
        failed = score.compare(self.root, paths, score.LOCK)
        self.assertFalse(failed["eligible"])
        self.assertFalse(failed["endpoints"]["none"]["print"]["identical"])
        self.assertAlmostEqual(failed["endpoints"]["full"]["print"]["delta"]["seconds"], -2.)
        for key in ("legacy", "paired", "interactions"):
            self.assertNotIn(key, failed)


if __name__ == "__main__":
    unittest.main()
