"""CPU evidence tests for the v1 fields comparison. All rows and reports are invented."""
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import score_v1_fields as audit
from score_v1_fields import paired, runner, study, vision
import test_study as fixtures

PINS = dict(text=fixtures.ADAPTER, fields="b" * 64, vision="c" * 64, vision_fields="d" * 64)
NEW = PINS["vision"], PINS["vision_fields"]


def report(role):
    with_fields = role in ("fields", "vision_fields")
    variant = "vision12" if role.startswith("vision") else ("fields11" if with_fields else "paired10")
    obj = fixtures.training(variant, "v1", "full")
    obj["adapter_sha256"] = PINS[role]
    if with_fields:
        obj["sources"][2][2] = study.FIELDS
    for epoch in obj["metrics"]:
        epoch.update(targets=355383 if with_fields else 354671, paper_targets=256 if with_fields else 512)
    return obj


class Comparison(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.logs = {r: self.root / (p + "-train.json") for r, p in audit.PREFIX.items()}
        for role, path in self.logs.items():
            path.write_text(json.dumps(report(role)))
        self.enterContext(patch.multiple(runner, ADAPTER=PINS["text"], TRAINING=runner.digest(self.logs["text"]),
                                         DEVICE=audit.sha256(fixtures.GPU.encode()).hexdigest()))
        self.enterContext(patch.multiple(audit, FIELDS_ADAPTER=PINS["fields"],
                                         FIELDS_TRAIN=runner.digest(self.logs["fields"])))

    def test_pins_and_archived_guard(self):
        result = audit.training(self.root, *NEW)
        self.assertEqual({k: v["adapter_sha256"] for k, v in result["training"].items()}, PINS)
        for role, value in result["training"].items():
            self.assertEqual(value["trainable"], 3096576 if role.startswith("vision") else 2506752)
            self.assertEqual(value["metrics"][1]["paper_targets"], 256 if role.endswith("fields") else 512)
        with self.assertRaises(ValueError):
            study.training_report("vision12", "v1", "full", self.logs["vision_fields"], NEW[1])
        for pins in ((None, NEW[1]), (NEW[0], None), NEW[::-1], (NEW[0], "D" * 64),
                     (NEW[0], PINS["text"]), (PINS["fields"], NEW[1]), (NEW[0], NEW[0]), (NEW[0], "a" * 63)):
            with self.subTest(pins=pins), self.assertRaises(ValueError):
                audit.training(self.root, *pins)
        with self.assertRaises(ValueError):
            audit.training(self.root, *NEW, controls_only=True)
        with patch.object(audit, "VISION_SCORER", "0" * 64), self.assertRaises(ValueError):
            audit.training(self.root, *NEW)
        self.logs["fields"].write_text(self.logs["fields"].read_text() + " ")
        with self.assertRaisesRegex(ValueError, "historical"):
            audit.training(self.root, None, None, controls_only=True)

    def test_crossed_recipe_drift(self):
        path = self.logs["vision_fields"]
        for keys, value in (
            (("vision_tail",), 1), (("vision_tail",), False), (("trainable",), 2506752),
            (("scripts", "train.py"), study.TRAINERS["fields11"]), (("scripts", "adapter.py"), study.TEXT),
            (("sources", 1, 2), study.BN["small"]), (("sources", 2, 2), study.PAPER),
            (("sources", 2, 4), study.DEV["print"]), (("base_revision",), study.bench.MODELS["base"].revision),
            (("epochs",), 1), (("steps",), 3874.), (("batch",), 16), (("seed",), 42), (("rank",), 8),
            (("metrics", 0, "paper_targets"), 512), (("metrics", 1, "targets"), 354671),
            (("metrics", 1, "targets"), 355383.), (("metrics", 1, "epoch"), 1),
            (("metrics", 1, "dev_nll", "paper"), True), (("metrics", 0, "train_nll"), -0.1),
            (("gpu_uuid",), "53cf1464-efbe-4a45-a60a-998b52749357"), (("seconds",), 200),
            (("peak_allocated_mib",), 50), (("input_pipeline",), {}), (("extra",), "PRIVATE")):
            obj = part = report("vision_fields")
            for key in keys[:-1]:
                part = part[key]
            part[keys[-1]] = value
            path.write_text(json.dumps(obj))
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                audit.training(self.root, *NEW)
        path.write_text('{"vision_tail":true,' + json.dumps(report("vision_fields"))[1:])
        with self.assertRaises(ValueError):
            audit.training(self.root, *NEW)
        path.write_text(json.dumps(report("vision_fields")))
        self.logs["vision"].write_text(json.dumps(dict(report("vision_fields"), adapter_sha256=NEW[0])))
        with self.assertRaises(ValueError):
            audit.training(self.root, *NEW)

    def grid(self):
        def item(i, **kwargs):
            return dict(id=str(i), image_sha256="PRIVATE-HASH", **kwargs)

        wording = ["A"] * 23 + ["B"] * 31 + ["C"] * 445
        records = dict(bn=[item(i, ref=ref, writer=f"PRIVATE-WRITER-{i%4}") for i, ref in enumerate(wording)],
                       bps=[item(0, ref="০৩", writer="PRIVATE-SHEET")],
                       paper=[item(0, ref="", split="negative")], print=[item(0, ref="PRIVATE ০৩", split="dev")])
        fields = [(bg, "PRIVATE", mode) for bg in ("frame", "dust") for mode in study.field_contrast.MODES]
        fields = fields[::2] + fields[1::2]  # keep groups interleaved and modes out of order
        contrast = [item(i) for i in range(len(fields))]
        self.enterContext(patch.object(study, "manifest", side_effect=lambda items, pin: items))
        self.enterContext(patch.object(study, "wording_pools", return_value=dict(small={"A"}, full={"A", "B"})))
        self.enterContext(patch.object(study, "matched_fields", return_value=(contrast, fields)))
        self.enterContext(patch.object(paired, "SIZES", dict(bn=499, bps=1, paper=1, print=1, contrast=8)))
        history = {}
        for role, prefix in audit.PREFIX.items():
            for name, items in dict(records, contrast=contrast).items():
                answers = [v.get("ref", "") for v in items]
                if name == "contrast":
                    answers = ["" if mode == "blank" else value for _, value, mode in fields]
                    for i, (bg, _, mode) in enumerate(fields):
                        if bg == "frame" and mode == "small" and role == "text":
                            answers[i] = ""
                        if bg == "dust" and mode == "blank" and role == "vision_fields":
                            answers[i] = "8"
                elif name == "paper" and role == "fields":
                    answers = ["7"]
                elif name == "bn" and role == "vision_fields":
                    answers[0] = ""
                elif name == "bps" and role == "vision":
                    answers = ["03"]
                elif name == "print" and role == "fields":
                    answers = ["PRIVATE ৩"]
                path = self.root / (prefix + "-" + name)
                with patch.dict(study.bench.MODELS, base=study.bench.MODELS["v1"]):
                    meta = fixtures.write_run(path, items, answers, adapter=PINS[role])
                meta["timestamp"] = "2026-12-17T00:00:00+00:00"
                (path / "summary.json").write_text(json.dumps(meta))
                if role in audit.CONTROLS:
                    history[f"{role}-{name}"] = vision.file_hashes(path)
        self.enterContext(patch.object(audit, "HISTORY", vision.canonical_sha(history)))
        return dict(records, small=[], full=[])

    def test_complete_pairs_and_interactions(self):
        data = self.grid()
        result = audit.compare(self.root, data, *NEW)
        self.assertEqual(set(result["paired"]), {"text_vs_fields", "text_vs_vision", "text_vs_vision_fields",
                                                "fields_vs_vision", "fields_vs_vision_fields", "vision_vs_vision_fields"})
        pair = result["paired"]["vision_vs_vision_fields"]
        self.assertEqual(pair["bn"]["wording_by_pool"]["small_shared"]["outcomes"]["positive"]["lost"], 1)
        self.assertEqual(sum(v["changed"]["n"] for v in pair["bn"]["by_folder"]), 499)
        self.assertIn("sheet_ger_delta_95_pp", pair["bps"])
        self.assertEqual(pair["contrast"]["matched"]["all_four"]["lost"], 1)
        effects = result["interaction"]
        self.assertEqual(effects["bn"]["positive_edits"]["delta"], 1)
        self.assertEqual(effects["bps"]["events"]["script_only"]["delta"], -1)
        self.assertEqual(effects["print"]["events"]["dropped_leading_zero"]["delta"], -1)
        self.assertEqual(effects["paper"]["events"]["blank_digits"]["delta"], -1)
        self.assertNotIn("positive_edits", effects["paper"])
        modes = effects["contrast"]["by_mode"]
        self.assertEqual(modes["small"]["events"]["omitted"]["delta"], 1)
        self.assertEqual(modes["blank"]["events"]["false_read"]["delta_pp"], 50.)
        group = effects["contrast"]["all_four"]
        self.assertEqual(group["patterns"], {"0111": 1, "1110": 1})
        self.assertEqual((group["fields_on_text"], group["fields_on_vision"], group["delta"]), (1, -1, -2))
        self.assertEqual(group["delta_pp"], -100.)
        for forbidden in ("PRIVATE", "raw_hyp", fixtures.GPU):
            self.assertFalse(forbidden in json.dumps(result), "unexpected private data in aggregate output")
        self.logs["vision_fields"].unlink()
        self.logs["vision"].unlink()
        controls = audit.compare(self.root, data, None, None, controls_only=True)
        self.assertEqual(controls["interaction"], {})
        self.assertEqual(controls["paired"], {"text_vs_fields": result["paired"]["text_vs_fields"]})

    def test_wrong_arm_and_archived_files(self):
        data = self.grid()
        path = self.root / "v1fields44-full-bn/summary.json"
        path.write_text(json.dumps(dict(json.loads(path.read_text()), adapter_sha256=NEW[0])))
        with self.assertRaisesRegex(ValueError, "adapter"):
            audit.compare(self.root, data, *NEW)
        path = self.root / "fields11-v1-full-paper/batches.jsonl"
        path.write_text(path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "historical"):
            audit.compare(self.root, data, None, None, controls_only=True)

    def test_caps_and_fixed_denominators(self):
        fields = [("background", "word", mode) for mode in study.field_contrast.MODES]
        clean = [dict(hyp="" if mode == "blank" else "word", truncated=False) for _, _, mode in fields]
        capped = [dict(clean[0], truncated=True), *clean[1:]]
        samples = {r: capped if r == "vision" else clean for r in PINS}
        counts = audit.difference(1, 1, 1, 0, 1)
        self.assertEqual(audit.group_patterns(samples, fields, counts)["patterns"], {"1101": 1})
        with self.assertRaises(ValueError):
            audit.group_patterns(samples, fields[:-1], counts)
        with self.assertRaises(ValueError):
            audit.group_patterns(samples, fields, audit.difference(1, 1, 1, 1, 1))
        with self.assertRaises(ValueError):
            audit.interaction({"events": {"exact": {"n": 4}}}, {"events": {"exact": {"n": 3}}})

    def test_cli_requires_both_pins(self):
        for args in ([], ["--vision-sha", NEW[0]], ["--fields-sha", NEW[1]],
                     ["--verify-controls", "--vision-sha", NEW[0], "--fields-sha", NEW[1]],
                     ["--verify-training", "--vision-sha", NEW[0], "--fields-sha", NEW[1], "--bn", "somewhere"]):
            with patch("sys.argv", ["score_v1_fields.py", str(self.root), *args]), redirect_stderr(StringIO()), \
                    self.assertRaises(SystemExit) as error:
                audit.main()
            self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
