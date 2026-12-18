"""Synthetic-only regression checks for the default35 comparison."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import score_default35 as run
import study
import test_study as fixtures


def predictions(texts, capped=()):
    return [dict(id=str(i), image_sha256=str(i), raw_hyp=t, hyp=t.strip(), prompt_tokens=7,
                 tokens=256 if i in capped else 2 if t else 1, truncated=i in capped)
            for i, t in enumerate(texts)]


class Pairs(unittest.TestCase):
    def test_change_without_accuracy_movement_and_distinct_wrong_answers(self):
        refs = ["A"] * 5
        a = predictions([" A ", "A", "b", "b", "b"])
        b = predictions(["A", "b", "A", "b", "c"])
        p = run.paired("print", a, b, refs)
        self.assertEqual(p["outcomes"]["positive"], dict(n=5, both_right=1, lost=1, gained=1,
                                                        both_wrong_same=1, both_wrong_different=1))
        self.assertEqual(p["changed"]["normalized"], 3)
        self.assertEqual(p["changed"]["raw_changed_same_normalized"], 1)
        self.assertEqual(p["events"]["exact"], dict(n=5, left=2, right=2, added=1, removed=1))
        self.assertEqual(p["positive_edits"]["delta"], 0)
        for bad in (list(reversed(b)), b[:-1], [dict(b[0], prompt_tokens=8), *b[1:]]):
            with self.assertRaises(ValueError):
                run.paired("print", a, bad, refs)

    def test_values_script_caps_blanks_and_unobserved_tokens(self):
        refs = ["০৩", "০৩", "০৩", "a", "", "", "", "b"]
        a = predictions(["03", "৩", "৩", "a", "", " ", "x", "b"])
        b = predictions(["০৩", "০৩", "৪", "a", "", "4", "", "b"], capped={3, 4})
        b[-1]["tokens"] += 1
        p = run.paired("print", a, b, refs)
        self.assertEqual(p["outcomes"]["digit_values"], dict(n=3, both_right=1, gained=1, lost=0,
                                                             both_wrong_same=0, both_wrong_different=1))
        self.assertEqual(p["outcomes"]["blank"]["lost"], 2)
        expected = dict(script_only=(1, 0), dropped_leading_zero=(2, 0), capped_empty=(0, 1),
                        whitespace_only=(1, 0), blank_digits=(0, 1), capped_match=(0, 2))
        for event, counts in expected.items():
            self.assertEqual((p["events"][event]["left"], p["events"][event]["right"]), counts)
        self.assertEqual(p["changed"]["observable"], 8)
        self.assertEqual(p["changed"]["digit_values"], 3)
        self.assertEqual(p["changed"]["cap"], 2)
        self.assertEqual(p["changed"]["raw"], 5)

    def test_handwriting_normalization_and_low_overlap(self):
        p = run.paired("bn", predictions(['"লোক" ।', "a"]), predictions(["লোক।", "b"]), ["লোক।", "a"])
        self.assertEqual(p["events"]["low_overlap"]["added"], 1)
        self.assertEqual(p["changed"]["raw"], 2)
        self.assertEqual(p["changed"]["normalized"], 1)

    def test_matched_four_mode_safety(self):
        fields = [("frame", "০৭", m) for m in ("small", "normal", "blank", "faint")]
        a, b = predictions(["০৭", "০৭", "", "০৭"]), predictions(["", "০৭", "", "07"], capped={2})
        result = run.contrast(a, b, fields)
        self.assertEqual(result["matched"]["all_four"]["lost"], 1)
        self.assertEqual(result["matched"]["both_normal_exact_small"]["lost"], 1)
        self.assertEqual(result["by_mode"]["faint"]["events"]["script_only"]["added"], 1)
        self.assertEqual(result["by_mode"]["blank"]["events"]["blank_correct"]["removed"], 1)
        with self.assertRaises(ValueError):
            run.contrast(a, b, [*fields[:-1], fields[0]])


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return study.digest(path)


def issue(root, role, update=None, alter_strict=None):
    file, _, adapter, strict = run.PINS[role]
    path = root / file
    mode = "prefetch" if role.endswith("prefetch") else "serial"
    report = fixtures.serial_report()
    report["input_pipeline"]["mode"] = mode
    report["adapter_sha256"] = adapter
    for epoch in report["metrics"]:
        epoch["targets"] = 355383
    if role == "prefetch":
        report["metrics"][1]["train_nll"] += .01
    if update:
        update(report)
    stamp = write(path, report)
    if strict:
        settings = dict(strict=True, cudnn_benchmark=False, cudnn_deterministic=True, workspace=":4096:8",
                        script=run.STRICT, projections=run.PROJECTIONS)
        profile = dict(base_revision=report["base_revision"], gpu_uuid=fixtures.GPU,
                       scripts={**report["scripts"], "train_inputs.py": study.SERIAL},
                       runner=run.PROJECTIONS, order=study.SERIAL_ORDER)
        receipt = dict(mode=mode, audit=None, settings=settings, profile=profile,
                       files={"training.json": stamp, "adapter.safetensors": adapter})
        if alter_strict:
            alter_strict(receipt)
        strict = write(path.with_name("strict.json"), receipt)
    run.PINS[role] = file, stamp, adapter, strict


def fake_run(path, records, texts, adapter):
    meta = fixtures.write_run(path, records, texts, adapter=adapter)
    meta["timestamp"] = "2026-12-17T13:00:00+00:00"
    write(path / "summary.json", meta)
    return meta


class Evidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.dict(run.PINS))
        self.enterContext(patch.object(run, "DEVICE", sha256(fixtures.GPU.encode()).hexdigest()))
        for role in run.PINS:
            issue(self.root, role)

    def test_role_and_support_bindings(self):
        proof = run.training(self.root)
        self.assertEqual(len(proof["training"]), 4)
        self.assertNotIn(fixtures.GPU, json.dumps(proof))
        with patch.object(run, "CODE", "e"*64), self.assertRaises(ValueError):
            run.training(self.root)
        for path in [self.root / spec[0] for spec in run.PINS.values()] + [
                self.root / ("strict24-" + m) / "strict.json" for m in ("serial", "prefetch")]:
            data = path.read_bytes()
            path.write_bytes(data + b" ")
            with self.assertRaisesRegex(ValueError, "frozen training"):
                run.training(self.root)
            path.write_bytes(data)
        for adjust in (lambda r: r["input_pipeline"].update(mode="prefetch"),
                       lambda r: r.update(steps=3873), lambda r: r["metrics"][0].update(targets=1),
                       lambda r: r["input_timing"].update(order_sha256="f"*64)):
            issue(self.root, "serial", adjust)
            with self.assertRaises(ValueError):
                run.training(self.root)
        issue(self.root, "serial")
        issue(self.root, "sprefetch", alter_strict=lambda r: r["settings"].update(strict=1))
        with self.assertRaises(ValueError):
            run.training(self.root)

    def test_wrong_adapter_gpu_reference_type_or_extra_metadata(self):
        path = self.root / "run"
        items = [dict(id="x", image_sha256="private", writer=1)]
        adapter = run.PINS["serial"][2]
        meta = fake_run(path, items, ["a"], adapter)
        run.inference(path, items, adapter)
        with self.assertRaises(ValueError):
            run.inference(path, items, run.PINS["sserial"][2])
        for bad in (dict(added="unsafe"), dict(gpu_uuid="12345678-5678-1234-1234-123456789abc"),
                    dict(seed=42.0), dict(timestamp="invalid")):
            write(path / "summary.json", dict(meta, **bad))
            with self.assertRaises(ValueError):
                run.inference(path, items, adapter)
        write(path / "summary.json", meta)
        row = path / "predictions.jsonl"
        row.write_text(row.read_text().replace('"writer": 1', '"writer": true'))
        with self.assertRaises(ValueError):
            run.inference(path, items, adapter)

    def test_twenty_runs_retain_strict_disagreement_and_never_export_references(self):
        def item(i, text, **extra):
            return dict(id=str(i), ref=text, image_sha256="private-pixel", **extra)
        bn = [item(i, t, writer=str(i % 4)) for i, t in enumerate(["A"]*23 + ["B"]*31 + ["C"]*445)]
        labels = [("frame", "SECRET-VALUE", m) for m in study.field_contrast.MODES]
        items = dict(bn=bn, bps=[item(0, "০১", writer="sheet")], print=[item(0, "x", split="dev")],
                     paper=[item(0, "", split="negative")])
        fields = [dict(id=mode, image_sha256="private-pixel") for _, _, mode in labels]
        self.enterContext(patch.object(study, "manifest", side_effect=lambda data, _: data))
        self.enterContext(patch.object(study, "wording_pools", return_value=dict(small={"A"}, full={"A", "B"})))
        self.enterContext(patch.object(study, "matched_fields", return_value=(fields, labels)))
        self.enterContext(patch.object(run, "SIZES", dict(bn=499, bps=1, print=1, paper=1, contrast=4)))
        for role, (_, _, adapter, _) in run.PINS.items():
            prefix = "default35-" + role + "-"
            for name, data in items.items():
                texts = [r["ref"] for r in data]
                if name == "bps" and role == "sprefetch":
                    texts = ["01"]
                fake_run(self.root / (prefix + name), data, texts, adapter)
            fake_run(self.root / (prefix + "contrast"), fields, [""] + ["SECRET-VALUE"]*3, adapter)
        report = run.compare(self.root, dict(items, small=[], full=[]))
        self.assertEqual(len(report["paired"]), 6)
        paired = report["paired"]["sserial_vs_sprefetch"]
        self.assertFalse(paired["bps"]["same_prediction_bytes"])
        self.assertEqual(paired["bps"]["events"]["script_only"]["added"], 1)
        self.assertEqual(paired["contrast"]["matched"]["all_four"]["both_right"], 1)
        self.assertTrue(paired["bn"]["same_prediction_bytes"])
        for private in (fixtures.GPU, "SECRET-VALUE", "private-pixel", '"sheet"', "raw_hyp"):
            self.assertNotIn(private, json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    unittest.main()
