"""Synthetic OCR split, provenance and metric tests."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import render_ocr_lines as render
import score_ocr_lines as score


class LineTests(unittest.TestCase):
    def setUp(self):
        self.runtime = dict(torch="2.8.0+cu128", cuda="12.8", transformers="5.14.1",
                            text_attention="sdpa", vision_attention="sdpa", mrope_section=[16, 24, 24],
                            gpu="L40S", gpu_uuid="same-device")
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
        # The first batch runs twice. Batch two grows the cache and the
        # partial last batch replaces it again. Each cache needs two eager calls.
        batches = [dict(n=2, tokens=8, padded_input_width=200),
                   dict(n=2, tokens=10, padded_input_width=389),
                   dict(n=2, tokens=7, padded_input_width=220),
                   dict(n=1, tokens=4, padded_input_width=190)]
        rows = [dict(tokens=k) for k in (5, 3, 8, 2, 4, 3, 4)]
        self.assertEqual(score.graph_counts(rows, batches, 2), (3, 15))
        info = dict(strategy="graph", cache_floor=512, captures=3, replays=15, script_sha256=score.GRAPH_RUNNER)
        summary = dict(self.runtime, batch_size=2, warmup=batches[0], decode_experiment=info)
        score.check_experiment(summary, rows, batches)
        for change in [dict(strategy="static"), dict(captures=0), dict(replays=True), dict(cache_floor=42),
                       dict(script_sha256="0" * 64), dict(captures=1, replays=19),
                       dict(captures=1000000, replays=1000000), dict(captures=0, replays=0)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                score.check_experiment(dict(summary, decode_experiment=dict(info, **change)), rows, batches)
        for key in ("torch", "cuda", "transformers", "text_attention", "vision_attention", "mrope_section"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                score.check_experiment(dict(summary, **{key: "wrong"}), rows, batches)
        for key in ("n", "padded_input_width", "tokens"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                score.check_experiment(dict(summary, warmup=dict(batches[0], **{key: 99})), rows, batches)

    def test_unused_graph_rejected(self):
        batch = dict(n=1, tokens=2, padded_input_width=100)
        info = dict(strategy="graph", cache_floor=512, captures=0, replays=0, script_sha256=score.GRAPH_RUNNER)
        summary = dict(self.runtime, batch_size=1, warmup=batch, decode_experiment=info)
        with self.assertRaisesRegex(ValueError, "unused"):
            score.check_experiment(summary, [dict(tokens=2)], [batch])

    def test_experimental_controls_must_match(self):
        base = dict(self.runtime, repo="base", revision="a", batch_size=8, script_sha256=score.UNTRIMMED,
                    input_sha256="manifest", prompt="OCR:", decode={}, dtype="torch.bfloat16")
        argv = ["score_ocr_lines.py", "--experimental", "manifest", "dynamic", "graph"]
        for change in (dict(batch_size=16), dict(repo="v1", revision="b"),
                       dict(gpu_uuid="different"), dict(text_attention="eager")):
            runs = [(base, [self.row]), (dict(base, **change), [self.row])]
            with self.subTest(change=change), patch("sys.argv", argv), patch.object(score, "read_rows"), \
                    patch.object(score, "load_run", side_effect=runs), contextlib.redirect_stderr(io.StringIO()), \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                score.main()

    def test_reject_incomplete_or_altered_runs(self):
        ref = dict(id="a", ref=self.row["ref"], image_sha256="fake")
        manifest = [ref]
        snap = score.bench.MODELS["base"]
        batch = dict(n=1, tokens=5, padded_input_width=10, seconds=1.5, generate_seconds=1.0)
        row = dict(self.row, engine=snap.repo, revision=snap.revision, tokens=5, prompt_tokens=10)
        summary = dict(self.runtime, repo=snap.repo, revision=snap.revision, empty=0, truncated=0, warmup=batch,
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
            (root / "summary.json").write_text(json.dumps(dict(summary, adapter_sha256="1" * 64)))
            with self.assertRaisesRegex(ValueError, "Unexpected adapter"):
                score.load_run(root, manifest, allow_adapter=True)
            self.assertEqual(score.load_run(root, manifest, allow_adapter=True, adapter_parents=("base",))[1], [row])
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
