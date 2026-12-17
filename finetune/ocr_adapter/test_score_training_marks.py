"""CPU-only synthetic evidence for the marks26 scoring boundary."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import score_training_marks as marks
import study
import test_study as fixtures
import train_marks as entry


def train(folder, arm, adapter, adjust=None):
    folder.mkdir(exist_ok=True)
    report = fixtures.training("fields11", "v1", "small")
    report["adapter_sha256"] = adapter
    report["sources"][0] = list(entry.bps(arm))
    for epoch in report["metrics"]:
        epoch["targets"] = 91942
    if adjust:
        adjust(report)
    config = {k: v for k, v in report.items() if k not in marks.FINAL}
    (folder / "config.json").write_text(json.dumps(config))
    file = folder / "training.json"
    file.write_text(json.dumps(report))
    receipt = entry.receipt(arm, entry.digest(file), adapter)
    (folder / "marks.json").write_text(json.dumps(receipt))


def predict(folder, items, texts, adapter):
    # The shared synthetic writer defaults to base. Use v1 for this fixture only.
    with patch.dict(study.bench.MODELS, base=study.bench.MODELS["v1"]):
        meta = fixtures.write_run(folder, items, texts, adapter=adapter)
    meta["timestamp"] = "2026-12-17T13:00:00+00:00"
    (folder / "summary.json").write_text(json.dumps(meta))


class PairTests(unittest.TestCase):
    def test_zeroes_script_and_extra_digits(self):
        for text, value, script, fewer in (("০ ১", True, False, False), ("01", True, True, False),
                                           ("১", False, False, True), ("০২", False, False, False)):
            flags = marks.events("০১", text, False)
            self.assertEqual([flags[k] for k in ("digit_value", "script_only", "fewer_digits")],
                             [value, script, fewer])
        self.assertTrue(marks.events("A", "A8", False)["invented_digits"])
        self.assertTrue(marks.events("", "২", False)["blank_digits"])

    def test_caps_and_omissions(self):
        result = marks.events("১", "১", True)
        self.assertTrue(result["capped_match"])
        self.assertFalse(result["digit_exact"] or result["digit_value"] or result["exact"])
        self.assertTrue(marks.events("", "", True)["capped_empty"])
        self.assertFalse(marks.events("", "", True)["blank_correct"])
        self.assertTrue(marks.events("২", "", False)["omitted"])

    def test_paired_gains_losses_and_order(self):
        def rows(values):
            return [dict(id=i, image_sha256=str(i), prompt_tokens=5, raw_hyp=t, hyp=t.strip(), truncated=False)
                    for i, t in enumerate(values)]
        a, b = rows(["০", "9", "x", ""]), rows(["", "৯", " x ", "4"])
        refs = ["০", "৯", "x", ""]
        result = marks.paired("print", a, b, refs)
        self.assertEqual(result["changed"], dict(n=4, raw=4, normalized=3))
        self.assertEqual(result["events"]["exact"], dict(n=3, control=2, clean=2, added=1, removed=1))
        self.assertEqual(result["events"]["script_only"]["removed"], 1)
        self.assertEqual(result["events"]["false_read"]["added"], 1)
        self.assertEqual(result["positive_edits"]["delta"], 0)
        for bad in (b[::-1], b[:-1], [dict(b[0], prompt_tokens=8), *b[1:]]):
            with self.assertRaises(ValueError):
                marks.paired("print", a, bad, refs)


class MarksTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.weights = dict(control="a" * 64, clean="b" * 64)

    def test_isolation_and_arms(self):
        control, clean = marks.verifier("control"), marks.verifier("clean")
        self.assertEqual(study.BPS, control.BPS)
        self.assertNotEqual(clean.BPS, control.BPS)
        train(self.root, "clean", self.weights["clean"])
        marks.validate_training(clean, self.root, "clean", self.weights["clean"])
        with self.assertRaises(ValueError):
            marks.validate_training(control, self.root, "control", self.weights["clean"])
        with self.assertRaises(ValueError):
            marks.validate_training(clean, self.root, "clean", self.weights["control"])
        with self.assertRaises(ValueError):
            marks.verifier("other")
        with patch.object(marks, "ENTRY", "changed"), self.assertRaises(ValueError):
            marks.verifier("clean")

    def test_forged_training_metadata(self):
        sha = self.weights["control"]
        check = marks.verifier("control")

        def run():
            marks.validate_training(check, self.root, "control", sha)

        for update in (lambda r: r.update(input_pipeline={}),
                       lambda r: r["sources"][0].__setitem__(2, entry.MANIFESTS["clean"]),
                       lambda r: r.update(steps=1277), lambda r: r.update(trainable=3096576),
                       lambda r: [v.update(targets=91943) for v in r["metrics"]]):
            train(self.root, "control", sha, update)
            with self.assertRaises(ValueError):
                run()
        for file, key, value in (("marks", 'true', '1'), ("marks", '":4096:8"', '":16:8"'),
                                 ("config", '"batch": 8', '"batch": 16')):
            train(self.root, "control", sha)
            path = self.root / (file + ".json")
            path.write_text(path.read_text().replace(key, value))
            with self.assertRaises(ValueError):
                run()
        train(self.root, "control", sha)
        (self.root / "adapter.safetensors").write_bytes(b"wrong adapter")
        with self.assertRaises(ValueError):
            run()

    def test_all_five_runs_and_optional_bps_fields(self):
        # Replace only manifest lookup and rendering, leaving training and inference checks active.
        def item(i, label, **extra):
            return dict(id=str(i), image_sha256=str(i), ref=label, **extra)
        bn = [item(i, text, writer=str(i % 4)) for i, text in
              enumerate(["A"] * 23 + ["B"] * 31 + ["C"] * 445)]
        data = dict(bn=bn, bps=[item(1, "০১", writer="1")], print=[item(2, "x", split="dev")],
                    paper=[item(3, "", split="negative")], small=[], full=[])
        labels = [("frame", "A", mode) for mode in ("blank", "normal", "small", "faint")]
        inputs = [dict(id=k, image_sha256=k) for _, _, k in labels]
        self.enterContext(patch.object(study, "matched_fields", return_value=(inputs, labels)))
        numeric = [dict(id=k, ref="" if k == "blank" else "০", kind="isolated", view=k, sheet=1)
                   for k in ("normal", "faint", "small", "blank")]
        records = [dict(id=r["id"], image_sha256=r["id"]) for r in numeric]
        ref_sha = sha256((json.dumps(numeric, ensure_ascii=False) + "\n").encode()).hexdigest()
        self.enterContext(patch.object(marks.bps_fields, "REFERENCES", ref_sha))
        self.enterContext(patch.object(marks.bps_fields, "load", return_value=(records, numeric)))
        checks = {}
        for arm, sha in self.weights.items():
            stage = checks[arm] = marks.verifier(arm)
            stage.manifest = lambda rows, _: rows
            stage.wording_pools = lambda *_: dict(small={"A"}, full={"A", "B"})
            stage.matched_fields = study.matched_fields
            base = "marks26-v1-" + arm + "-"
            train(self.root / (base + "train"), arm, sha)
            for key in study.DEV:
                texts = [x["ref"] for x in data[key]]
                if key == "bps" and arm == "control":
                    texts = ["01"]
                predict(self.root / (base + key), data[key], texts, sha)
            predict(self.root / (base + "contrast"), inputs, ["", "A", "A", "A"], sha)
            texts = ["০", "০", "০", ""] if arm == "clean" else ["০", "0", "", "1"]
            predict(self.root / (base + "bpsfields"), records, texts, sha)
        self.enterContext(patch.object(marks, "verifier", side_effect=checks.get))
        result = marks.compare(self.root, *self.weights.values(), data)
        self.assertEqual(result["paired"]["bps"]["events"]["digit_exact"]["added"], 1)
        self.assertEqual(result["paired"]["bps"]["sheet_ger_delta_95_pp"], [-100., -100.])
        self.assertEqual(result["clean"]["contrast"]["paired"]["all_four_correct"], 1)
        self.assertNotIn(fixtures.GPU, json.dumps(result))
        self.assertNotIn("bpsfields", result["paired"])
        extra = marks.compare(self.root, *self.weights.values(), data, self.root)
        fields = extra["clean"]["bpsfields"]["paired"]["all"]
        self.assertEqual(fields["positive"]["gained"], 2)
        self.assertEqual(fields["blank"]["gained"], 1)
        self.assertEqual(fields["digits_value"]["gained"], 1)
        self.assertEqual(extra["paired"]["bpsfields"]["events"]["script_only"]["removed"], 1)
        path = self.root / "marks26-v1-clean-bps" / "summary.json"
        path.write_text(json.dumps(dict(json.loads(path.read_bytes()), intervention=True)))
        with self.assertRaises(ValueError):
            marks.compare(self.root, *self.weights.values(), data)


if __name__ == "__main__":
    unittest.main()
