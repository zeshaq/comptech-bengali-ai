"""Small synthetic observations only. No lab, validation data or model required."""
from copy import deepcopy
from importlib.util import find_spec
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import line_confidence as lc
import printed_confidence as pc


def example(text="ক", observed=True, label="ক"):
    key = "d" * 64
    identity = dict(id=key, image_sha256=key, img=key + ".png", width=40, height=18)
    box = [4, 3, 16, 15]
    words = [dict(text=text, score=.98, box=box)] if observed else []
    gaps = [[7, 9, -2.]] if observed else []
    row = dict(identity, contrast=103, words=words, gaps=gaps, extent=box if observed else [])
    ref = dict(identity, group="g", condition="clean", words=[dict(text=label, box=box)] if label else [])
    return ref, row


class Scoring(unittest.TestCase):
    def test_emitted_word_correctness_is_raw_and_not_a_script_conversion(self):
        for text, label, hit in [("ক", "ক", True), ("", "ক", False), ("1", "১", False),
                                 ("8", "৪", False), ("café", "cafe\u0301", False)]:
            ref, row = example(text=text, label=label)
            self.assertEqual(lc.targets(ref, row), ([hit], hit, {0: 0}))

    def test_extra_degrades_line(self):
        ref, row = example()
        row["words"].append(dict(box=[20, 3, 29, 15], score=.999, text="৭"))
        row.update(gaps=row["gaps"] + [[16, 20, 0.0]], extent=[4, 3, 29, 15])
        self.assertEqual(lc.targets(ref, row), ([True, False], False, {0: 0}))
        words, line = lc.features(row)
        self.assertEqual([w["neighboring"] for w in words], [1., 1.])
        self.assertAlmostEqual(words[0]["internal"], math.exp(-2))
        self.assertEqual(line["regions"], 2)

    def test_missing_extent_and_words(self):
        ref, row = example(observed=False)
        self.assertEqual(lc.targets(ref, row), ([], None, {}))
        self.assertEqual(lc.features(row), ([], None))
        self.assertEqual(lc.apply({}, row), dict(id=row["id"], word_scores=[], line_score=None))

    def test_threshold_is_inclusive_and_extent_is_checked(self):
        ref, row = example()
        row["words"][0]["box"] = row["extent"] = [4, 3, 10, 15]
        self.assertEqual(lc.targets(ref, row)[:2], ([True], True))
        row["words"][0]["box"] = [4, 3, 9, 15]
        self.assertEqual(lc.targets(ref, row)[:2], ([False], False))
        with self.assertRaises(ValueError):
            lc.partition(row)

    def test_invalid_score_gaps_and_pixels(self):
        _, seed = example()
        for change in ({"contrast": True}, {"contrast": 256}, {"height": 4}, {"gaps": [[7, 9, 0.]]},
                       {"gaps": [[6, 9, -.2], [8, 10, -.3]]}, {"gaps": [[2, 4, -1.]]},
                       {"gaps": [[6, 7, math.nan]]}, {"condition": "clean"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                lc.features(dict(seed, **change))
        for score in (-.1, 2, True, math.nan):
            with self.subTest(score=score), self.assertRaises(ValueError):
                row = deepcopy(seed)
                row["words"][0]["score"] = score
                lc.features(row)

    def test_risk_and_recall_are_separate(self):
        cases = [example(), example(text="ভুল"), example(label=""), example(observed=False),
                 example(observed=False, label="")]
        refs, rows = zip(*cases, strict=True)
        scores = [dict(id=row["id"], word_scores=[.99] if row["words"] else [],
                       line_score=.9 if row["words"] else None) for row in rows]
        d = pc.evaluate(refs, rows, scores, intervals=False)["scopes"]["all"]
        self.assertAlmostEqual(d["word_recall"], 1/3)
        self.assertEqual(d["counts"]["blank_correct"], 1)
        self.assertEqual(d["counts"]["no_line"], 1)
        self.assertEqual(d["counts"]["extra_ge99"], 1)
        self.assertEqual(d["counts"]["wrong_matched_ge99"], 1)
        self.assertEqual(d["counts"]["blank_lines_ge90"], 1)
        self.assertEqual(d["counts"]["blank_lines_ge99"], 0)
        self.assertEqual(d["estimates"]["word_estimate"]["selected"]["0.99"]["errors"], 2)
        self.assertIsNone(d["estimates"]["line_estimate"]["selected"]["0.99"]["risk"])
        self.assertEqual(d["estimates"]["line_estimate"]["selected"]["0.9"]["n"], 3)
        self.assertEqual(d["estimates"]["word_estimate"]["n"], 3)

    def test_reliability_at_extremes_and_empty(self):
        values = [(0., False), (.99, False), (1., True), (1., False)]
        report = pc.reliability(values, 2)
        self.assertEqual(sum(b["n"] for b in report["bins"]), 4)
        self.assertEqual(report["bins"][-1]["n"], 3)
        self.assertAlmostEqual(report["brier"], (1 + .99**2)/4)
        self.assertTrue(math.isfinite(report["log_loss"]))
        self.assertIsNone(pc.reliability([], 2)["ece"])

    def test_wrong_split_refused_before_observations_read(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "summary.json").write_bytes(pc.pack(dict(input_sha256=pc.VALIDATION)))
            with self.assertRaisesRegex(ValueError, "sealed"):
                pc.load_run(path, path, "different")
            (path / "summary.json").write_bytes(pc.pack(dict(input_sha256="different")))
            (path / "manifest.jsonl").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "blind manifest"):
                pc.load_run(path, path, pc.digest(b""))

    def test_seal_requires_same_device_later_time_and_single_submission(self):
        with TemporaryDirectory() as tmp:
            parent = Path(tmp)
            run, stage = parent/"run", parent/"stage"
            for p in (run, stage):
                p.mkdir(mode=0o700)
            metadata = run/"summary.json"
            model = dict(checkpoint="id", created="2026-12-17T09:00:00+00:00", fit=dict(gpu=pc.digest(b"a")))
            info = dict(model_sha256="id", gpu="a", timestamp=model["created"], observations_sha256="first",
                        input_sha256=pc.VALIDATION)
            metadata.write_bytes(pc.pack(info))
            with self.assertRaises(ValueError):
                pc.seal(stage, run, model, "seal")
            info["timestamp"] = "2026-12-17T09:01:00+00:00"
            metadata.write_bytes(pc.pack(dict(info, gpu="b")))
            with self.assertRaises(ValueError):
                pc.seal(stage, run, model, "seal")
            metadata.write_bytes(pc.pack(info))
            expected = pc.seal(stage, run, model, "seal")
            self.assertEqual(pc.seal(stage, run, model, "seal"), expected)
            with self.assertRaises(ValueError):
                pc.seal(stage, run, model, "other")
            metadata.write_bytes(pc.pack(dict(info, observations_sha256="second")))
            with self.assertRaises(ValueError):
                pc.seal(stage, run, model, "seal")

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_intercept_regularization_and_predictor(self):
        head = lc.fit_head([{"x": 2}] * 4, [True, True, True, False])
        self.assertAlmostEqual(lc.estimate(head, {"x": 2}), .75, places=6)
        with self.assertRaises(ValueError):
            lc.fit_head([{"x": 1}] * 2, [True, True])
        refs, rows = zip(example(), example(text="0", label="১"), example(label=""), strict=True)
        model = lc.fit(refs, rows)
        for row in rows:
            out = lc.apply(model, row)
            self.assertEqual(len(out["word_scores"]), 1)
            self.assertTrue(0 < out["line_score"] < 1)
        result = pc.brier_differences({"x": [3, 2, .3, .4, .5]})
        self.assertAlmostEqual(result["word_ctc"][0], .1)
        self.assertAlmostEqual(result["line_product"][1], .2)


if __name__ == "__main__":
    unittest.main()
