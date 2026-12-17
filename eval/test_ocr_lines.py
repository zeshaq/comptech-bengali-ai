"""Synthetic OCR split, provenance and metric tests."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import render_ocr_lines as render
import score_ocr_lines as score


class LineTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(id="a", image_sha256="fake", condition="clean", language="bn",
                        split="test", ref="খ ১৫", hyp="খ 15", raw_hyp="খ 15 ", truncated=False)

    def test_splits_and_repeated_renderings(self):
        dev = set(render.texts("dev"))
        test = set(render.texts("test"))
        self.assertEqual((len(dev), len(test)), (32, 64))
        self.assertFalse({t for _, t in dev} & {t for _, t in test})
        for split, n in [("dev", 128), ("test", 256), ("negative", 16), ("stress", 35)]:
            samples = list(render.samples(split))
            self.assertEqual(len(samples), n)
            self.assertEqual(len({r["id"] for _, r in samples}), n)
            self.assertEqual(len({img.tobytes() for img, _ in samples}), n)
            for img, row in samples:
                self.assertEqual(row["ref"] == "", split == "negative")
                if split != "negative":
                    self.assertLess(img.getextrema()[0], 100)

    def test_digit_errors_and_whitespace(self):
        line = score.measure(self.row)
        self.assertEqual(line["digit_changes"], 1)
        self.assertEqual(line["digit_value_changes"], 0)
        self.assertEqual(score.measure(dict(self.row, ref="খ ০১৫"))["digit_value_changes"], 1)
        self.assertEqual(score.measure(dict(self.row, hyp="খ ৫১"))["digit_value_changes"], 1)
        self.assertEqual((line["g_err"], line["g_ref"]), (2, 4))
        self.assertEqual(line["exact"], 0)
        other = dict(self.row, hyp="খ  ১৫")
        self.assertEqual(score.measure(other)["exact"], 1)
        changes = score.score([self.row], [dict(self.row, raw_hyp="খ 15")])["all"]
        self.assertEqual(changes["changed_raw"], 1)
        self.assertEqual(changes["changed_normalized"], 0)
        self.assertEqual(score.measure(dict(self.row, ref="খ"))["invented_digits"], 1)

    def test_no_text_probes(self):
        sample = dict(self.row, split="negative", ref="", hyp="।")
        metric = score.measure(sample)
        self.assertEqual((metric["nonempty"], metric["alphanumeric"]), (1, 0))
        self.assertNotIn("g_ref", metric)
        self.assertEqual(score.measure(dict(sample, hyp="০"))["alphanumeric"], 1)
        with self.assertRaises(ValueError):
            score.measure(dict(sample, split="test"))

    def test_experimental_runner_and_counters(self):
        script = Path(__file__).resolve().parents[1] / "scripts/bench_ocr_graph.py"
        self.assertEqual(hashlib.sha256(script.read_bytes()).hexdigest(), score.GRAPH_RUNNER)
        info = dict(strategy="graph", cache_floor=512, captures=1, replays=11, script_sha256=score.GRAPH_RUNNER)
        score.check_experiment(info)
        for change in [dict(strategy="static"), dict(captures=0), dict(replays=True), dict(cache_floor=42),
                       dict(script_sha256="0" * 64)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                score.check_experiment(dict(info, **change))

    def test_reject_incomplete_or_altered_runs(self):
        ref = dict(id="a", ref=self.row["ref"], image_sha256="fake")
        manifest = [ref]
        snap = score.bench.MODELS["base"]
        batch = dict(n=1, tokens=5, padded_input_width=10, seconds=1.5, generate_seconds=1.0)
        row = dict(self.row, engine=snap.repo, revision=snap.revision, tokens=5, prompt_tokens=10)
        summary = dict(repo=snap.repo, revision=snap.revision, empty=0, truncated=0,
                       **score.bench.summarize([batch]), script_sha256=score.UNTRIMMED, batch_size=1,
                       prompt=score.bench.PROMPT, decode=score.bench.DECODE, dtype="torch.bfloat16", seed=42,
                       input_sha256=hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "summary.json").write_text(json.dumps(summary))
            (root / "batches.jsonl").write_text(json.dumps(batch))
            predictions = root / "predictions.jsonl"
            predictions.write_text(json.dumps(row))
            self.assertEqual(score.load_run(root, manifest)[1], [row])
            info = dict(strategy="static", cache_floor=512, captures=0, replays=0, script_sha256=score.GRAPH_RUNNER)
            (root / "summary.json").write_text(json.dumps(dict(summary, decode_experiment=info)))
            with self.assertRaisesRegex(ValueError, "Unexpected OCR cache"):
                score.load_run(root, manifest)
            self.assertEqual(score.load_run(root, manifest, allow_experiment=True)[1], [row])
            (root / "summary.json").write_text(json.dumps(summary))
            for rows in [[], [row, row], [dict(row, ref="x")], [dict(row, engine="other")],
                         [dict(row, image_sha256="other")], [dict(row, tokens=4)], [dict(row, hyp="x")],
                         [dict(row, prompt_tokens=9)], [dict(row, truncated=True)]]:
                predictions.write_text("\n".join(map(json.dumps, rows)))
                with self.subTest(rows=rows), self.assertRaises(ValueError):
                    score.load_run(root, manifest)

            predictions.write_text(json.dumps(row))
            for changes in [dict(revision="xyz"), dict(adapter_sha256="0"*64), dict(script_sha256="0"*64),
                            dict(batch_size=True), dict(seconds=2.0), dict(seed=0)]:
                (root / "summary.json").write_text(json.dumps(dict(summary, **changes)))
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    score.load_run(root, manifest)
            (root / "summary.json").write_text(json.dumps(summary))
            for changes in [dict(seconds=True), dict(n=2), dict(generate_seconds=9.0), dict(tokens=4)]:
                (root / "batches.jsonl").write_text(json.dumps(dict(batch, **changes)))
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    score.load_run(root, manifest)


if __name__ == "__main__":
    unittest.main()
