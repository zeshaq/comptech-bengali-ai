"""CPU evidence tests with invented counts and outputs. No recorded OCR examples."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import score_strength as score
import test_study as fixtures
from score_strength import runner, study


def checksum(data):
    return sha256(data).hexdigest()


class Retention(unittest.TestCase):
    def test_caps_script_blanks_and_nonmonotone_paths(self):
        answers = (("03", "", "x"), ("০৩", "", "x"), ("০৩", "", "y"), ("৩", "x", "x"), ("০৩", "", "z"))
        samples = {q: [dict(hyp=a, truncated=q == 2) for a in answers[q]] for q in range(5)}
        paths = score.trajectories("contrast", samples, ["০৩", "", "x"])
        self.assertEqual(paths["digit_exact"]["patterns"], {"01001": 1})
        self.assertEqual(paths["digit_value"]["patterns"], {"11001": 1})
        self.assertEqual(paths["blank_correct"]["patterns"], {"11001": 1})
        self.assertEqual(paths["exact"]["endpoints"]["stock_only"],
                         dict(n=1, q0=1, q1=1, q2=0, q3=1, q4=0))
        self.assertEqual(paths["exact"]["endpoints"]["full_only"]["q2"], 0)
        self.assertEqual(paths["exact"]["n"], 2)
        self.assertEqual(paths["exact"]["endpoints"]["both"]["n"], 0)


class Evidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        raw = fixtures.training("paired10", "v1", "full")
        for m in raw["metrics"]:
            m["targets"] = 354671
        self.training = self.root / "paired10-v1-full-train.json"
        self.training.write_text(json.dumps(raw))
        self.enterContext(patch.multiple(runner, DEVICE=checksum(fixtures.GPU.encode()),
                                         TRAINING=runner.digest(self.training), ADAPTER=fixtures.ADAPTER))

    def run_dir(self, split, q, items, texts, changes=None, merged=None):
        path = self.root / f"strength37-q{q}-{split}"
        with patch.dict(study.bench.MODELS, base=runner.PARENT):
            meta = fixtures.write_run(path, items, texts, adapter=runner.ADAPTER if q else None)
        proof = dict(runner.plan(split, q), initial_sha256="0"*64, merged_sha256=merged or str(q)*64)
        meta.update(timestamp="2026-12-17T01:00:00+00:00", lora_quarter=q,
                    strength_sha256=checksum(runner.encode(proof)))
        meta.update(changes or {})
        (path / "summary.json").write_text(json.dumps(meta))
        self.seal(path, proof)
        return path

    def seal(self, path, proof):
        evidence = dict(proof=proof, files={n: runner.digest(path / n) for n in runner.FILES})
        (path / "merge.json").write_bytes(runner.encode(evidence))

    def test_original_report_and_code(self):
        verified = score.training(self.root)
        self.assertEqual(verified["training"]["steps"], 3874)
        with patch.object(score, "RUNNER", "0"*64), self.assertRaisesRegex(ValueError, "code"):
            score.training(self.root)
        self.training.write_bytes(self.training.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "training"):
            score.training(self.root)

    def test_reject_tampering_and_swapped_roles(self):
        it = [dict(id="private", image_sha256="image", writer=1)]
        path = self.run_dir("bn", 2, it, ["x"])
        ok = score.receipt(path, "bn", 2)
        score.inference(path, ok, it, 2)
        for split, q in (("bn", 4), ("print", 2)):
            with self.assertRaises(ValueError):
                score.receipt(path, split, q)
        for change in (dict(denominator=2), dict(tf32_matmul=0), dict(merged_sha256="0"*64),
                       dict(merged_projections=71), dict(runner_sha256="f"*64)):
            self.seal(path, dict(ok["proof"], **change))
            with self.assertRaises(ValueError):
                score.receipt(path, "bn", 2)
        self.seal(path, ok["proof"])
        stream = path / "predictions.jsonl"
        stream.write_bytes(stream.read_bytes().replace(b'"writer": 1', b'"writer": true'))
        with self.assertRaises(ValueError):
            score.receipt(path, "bn", 2)
        self.seal(path, ok["proof"])
        with self.assertRaises(ValueError):
            score.inference(path, score.receipt(path, "bn", 2), it, 2)

    def test_changed_summaries_even_if_resealed(self):
        it = [dict(id="private", image_sha256="image")]
        for change in (dict(lora_quarter=2.), dict(lora_quarter=3), dict(strength_sha256="1"*64),
                       dict(gpu_uuid="ad684ad5-a37b-4c38-8a4b-f92cffcb4e7f"), dict(extra=1),
                       dict(seed=42.), dict(timestamp="2026-12-17"), dict(tokens=5)):
            path = self.run_dir("print", 2, it, ["x"], changes=change)
            with self.assertRaises(ValueError):
                score.inference(path, score.receipt(path, "print", 2), it, 2)

    def test_full_synthetic_grid(self):
        def item(i, **extra):
            return dict(id=str(i), image_sha256="hidden-image", **extra)

        bn = [item(i, ref=t, writer=f"hidden-{i % 4}") for i, t in
              enumerate(["A"]*23 + ["B"]*31 + ["C"]*445)]
        data = dict(bn=bn, bps=[item(0, ref="০৩", writer="hidden-sheet")],
                    print=[item(0, ref="HIDDEN-FIELD", split="dev")],
                    paper=[item(0, split="negative", ref="")])
        fields = [("frame", "HIDDEN-VALUE", mode) for mode in study.field_contrast.MODES]
        contrast = [item(i) for i in range(4)]
        self.enterContext(patch.object(study, "manifest", side_effect=lambda items, pin: items))
        self.enterContext(patch.object(study, "wording_pools", return_value=dict(small={"A"}, full={"A", "B"})))
        self.enterContext(patch.object(study, "matched_fields", return_value=(contrast, fields)))
        sizes = dict(bn=499, bps=1, print=1, paper=1, contrast=4)
        self.enterContext(patch.object(score.paired, "SIZES", sizes))
        endpoints = {}
        for q in range(5):
            for split, items in dict(data, contrast=contrast).items():
                if split == "contrast":
                    texts = [""] + ["HIDDEN-VALUE"]*2 + ["HIDDEN-VALUE" if q < 3 else ""]
                elif split == "bps":
                    texts = ["০৩" if q > 1 else "03"]
                else:
                    texts = [row["ref"] for row in items]
                path = self.run_dir(split, q, items, texts)
                if q in (0, 4):
                    endpoints[f"q{q}-{split}"] = runner.digest(path / "predictions.jsonl")
        with self.assertRaisesRegex(ValueError, "historical"):
            score.validate_grid(self.root)
        self.enterContext(patch.object(score, "ENDPOINTS", checksum(json.dumps(endpoints, sort_keys=True).encode())))
        report = score.compare(self.root, dict(data, small=[], full=[]))
        self.assertEqual(len(report["paired"]), 10)
        self.assertEqual(len(report["weights"]), 5)
        self.assertEqual(report["coefficients"]["q3"], .75)
        self.assertEqual(report["trajectories"]["bps"]["digit_exact"]["patterns"], {"00111": 1})
        self.assertEqual(report["trajectories"]["contrast"]["all_four"]["patterns"], {"11100": 1})
        self.assertEqual(report["paired"]["q0_vs_q4"]["bps"]["events"]["script_only"]["removed"], 1)
        for forbidden in ("hidden-", "HIDDEN-", "raw_hyp", fixtures.GPU):
            self.assertNotIn(forbidden, json.dumps(report, allow_nan=False))
        self.run_dir("paper", 3, data["paper"], [""], merged="a"*64)
        with self.assertRaisesRegex(ValueError, "inconsistent merge"):
            score.validate_grid(self.root)


if __name__ == "__main__":
    unittest.main()
