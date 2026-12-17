"""Threshold, identity and counter checks for the optional vision offset study."""
import json
import unittest

import ocr_offsets as study
from ocr_offsets import ocr, runner


class OffsetTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"id": str(i)} for i in range(5)]
        self.model = ocr.bench.MODELS["v1"]
        self.audit = dict(revision=self.model.revision, gpu="NVIDIA L40S", gpu_uuid="uuid",
                          seed=ocr.bench.SEED, n=5, batch_size=4, torch="2.8.0+cu128", cuda="12.8",
                          transformers="5.14.1", vision_attention="sdpa", dtype="torch.bfloat16",
                          model_source=runner.MODEL_SOURCE, vision_utils=runner.VISION_UTILS,
                          script_sha256=ocr.OFFSET_RUNNER, loader_sha256=ocr.UNTRIMMED,
                          input_sha256=study.sha256(json.dumps(self.rows, sort_keys=True).encode()).hexdigest(),
                          feature_sha256="b" * 64, projector=False, patches=100, warmup_patches=80,
                          seconds=dict(stock=[.2, .3], offsets=[.2, .1]))
        self.stats = dict(forwards=3, images=9, patches=180, projections=0,
                          script_sha256=ocr.OFFSET_RUNNER, model_source=runner.MODEL_SOURCE,
                          vision_utils=runner.VISION_UTILS)

    def test_both_scripts_are_pinned(self):
        self.assertEqual(runner.digest(runner.__file__), ocr.OFFSET_RUNNER)
        self.assertEqual(runner.digest(ocr.bench.__file__), ocr.UNTRIMMED)

    def test_rejects_incomplete_or_nonfinite_audit(self):
        args = (self.rows, 4, self.model, False)
        self.assertEqual(study.validate_audit(self.audit, *args)["stock"], .5)
        for changes in (dict(gpu_uuid=""), dict(projector=True), dict(patches=102), dict(warmup_patches=-4),
                        dict(patches=80), dict(warmup_patches=4),
                        dict(input_sha256="wrong"), dict(vision_utils="bad"), dict(feature_sha256="aabb"),
                        dict(seconds=dict(stock=[.5], offsets=[.1, .2])),
                        dict(seconds=dict(stock=[.5, float("inf")], offsets=[.1, .2]))):
            with self.subTest(change=changes), self.assertRaises(ValueError):
                study.validate_audit(dict(self.audit, **changes), *args)

    def test_layer_counts_include_warmup_and_remainder(self):
        batches = [dict(n=4), dict(n=1)]
        ocr.check_offsets(dict(vision_offsets=self.stats), batches, self.rows)
        for change in (dict(images=5), dict(images=12), dict(forwards=2), dict(patches=12), dict(projections=False),
                       dict(vision_utils="test"), dict(script_sha256="test"), dict(projections=2)):
            with self.assertRaises(ValueError):
                ocr.check_offsets(dict(vision_offsets=dict(self.stats, **change)), batches, self.rows)

    def test_variant_labels_must_match(self):
        args = (self.audit, 4, self.model)
        meta = dict(self.audit, vision_offsets=self.stats, peak_allocated_mib=100, peak_reserved_mib=200)
        study.validate_mode("offsets", meta, *args)
        for wrong in ("graph", "graph-offsets", "dynamic", "projector", "x-offsets"):
            with self.assertRaises(ValueError):
                study.validate_mode(wrong, meta, *args)
        for change in (dict(gpu_uuid="other"), dict(vision_offsets=dict(self.stats, patches=100)),
                       dict(peak_reserved_mib=99), dict(peak_allocated_mib=float("nan")),
                       dict(revision="other"), dict(decode_experiment=dict(strategy="static"))):
            with self.assertRaises(ValueError):
                study.validate_mode("offsets", dict(meta, **change), *args)

    def test_both_repeats_must_match_before_interpreting_speed(self):
        control = [dict(output_sha256="same", seconds=4)] * 2
        trials = [dict(output_sha256="same", seconds=2)] * 2
        valid = study.comparison(trials, control, 20)
        self.assertEqual((valid["rate"], valid["matched_speedup"]), (10, 2))
        for runs in (trials, control):
            changed = [runs[0], dict(runs[1], output_sha256="changed")]
            result = study.comparison(trials, changed, 20)
            self.assertFalse(result["matches_cache_control"])
            self.assertIsNone(result["matched_speedup"])

    def test_sweep_order_and_distinctness(self):
        def trial(index):
            return dict(timestamp=f"2026-12-17T12:00:{index:02d}+00:00")

        results = {mode: dict(trials=[trial(i), trial(11 - i)]) for i, mode in enumerate(study.MODES)}
        study.check_order(results)
        for wrong in (trial(0), trial(10), dict(timestamp="2026-12-18T00:00:00")):
            results["dynamic"]["trials"][1] = wrong
            with self.assertRaises(ValueError):
                study.check_order(results)


if __name__ == "__main__":
    unittest.main()
