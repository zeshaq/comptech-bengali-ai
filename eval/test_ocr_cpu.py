"""The private CPU comparison must stay distinct from GPU and other benchmark runs."""
import json
from pathlib import Path
import tempfile
import unittest
from hashlib import sha256

import ocr_cpu as trial
from score_ocr_lines import CPU_RUNNER, UNTRIMMED, bench, load_run
import bench_ocr_cpu as cpu


class WorkstationTests(unittest.TestCase):
    def setUp(self):
        self.refs = [dict(ref="কলম ১৫", img="dev.png", image_sha256="1" * 64)] * 2
        self.rows = trial.anonymous(self.refs)
        self.parent = bench.MODELS["base"]
        self.batch = dict(n=2, tokens=12, seconds=3., generate_seconds=2., padded_input_width=20)
        self.answers = [dict(row, hyp="কলম 15", raw_hyp="কলম 15 ", tokens=6, prompt_tokens=20,
                             truncated=False, engine=self.parent.repo, revision=self.parent.revision)
                        for row in self.rows]
        self.info = dict(cpu.SOFTWARE, device="cpu", threads=8, interop_threads=1, batch_size=8,
                         text_attention="sdpa", vision_attention="sdpa", mrope_section=[16, 24, 24],
                         script_sha256=CPU_RUNNER, loader_sha256=UNTRIMMED, seed=bench.SEED, decode=bench.DECODE,
                         timestamp="2026-12-17T11:00:00+00:00", peak_rss_kib=1024, warmup=self.batch,
                         load_seconds=1., repo=self.parent.repo, revision=self.parent.revision,
                         prompt=bench.PROMPT, dtype="torch.bfloat16", truncated=0, empty=0,
                         input_sha256=sha256(json.dumps(self.rows, sort_keys=True).encode()).hexdigest(),
                         **bench.summarize([self.batch]))

    def load(self, cpu_run=True, adapter=False, **changes):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "summary.json").write_text(json.dumps(dict(self.info, **changes)))
            (root / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in self.answers))
            (root / "batches.jsonl").write_text(json.dumps(self.batch) + "\n")
            return load_run(root, self.rows, cpu=cpu_run, allow_adapter=adapter, adapter_parents=("base",))

    def test_blind_records(self):
        cpu.validate(self.rows)
        self.assertNotEqual(self.rows[0]["id"], self.rows[1]["id"])
        for bad in (dict(ref="label"), dict(img="../other.png"), dict(id="abc")):
            with self.assertRaises(ValueError):
                cpu.validate([dict(self.rows[0], **bad)])

    def test_cpu_exclusive(self):
        self.assertEqual(self.load(), (self.info, self.answers))
        for bad in (dict(cpu_run=False), dict(loader_sha256="0"*64), dict(script_sha256=UNTRIMMED),
                    dict(batch_size=9), dict(threads=4), dict(interop_threads=2), dict(peak_rss_kib=0),
                    dict(warmup=dict(self.batch, tokens=22)), dict(gpu="L40S"), dict(adapter_script=cpu.ADAPTER),
                    dict(transformers="wrong"), dict(vision_attention="eager"), dict(device="cuda")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.load(**bad)
        self.answers[0]["ref"] = "label"
        with self.assertRaisesRegex(ValueError, "record fields"):
            self.load()

    def test_adapter_whitelist(self):
        args = dict(adapter_sha256="1"*64)
        with self.assertRaises(ValueError):
            self.load(**args)
        with self.assertRaises(ValueError):
            self.load(adapter=True, **args)
        self.load(adapter=True, adapter_script=cpu.ADAPTER, **args)

    def test_disagreement_includes_digit_script(self):
        answers = [dict(r, hyp="কলম ১৫", raw_hyp="কলম ১৫", tokens=7) for r in self.answers]
        stats = trial.compare(self.refs, self.answers, answers, trial.hn)
        self.assertEqual((stats["gpu_edits"], stats["cpu_edits"], stats["changed"]), (4, 0, 2))
        self.assertEqual(stats["disagreement_edits"], 4)
        self.assertEqual(stats["output_lengths_changed"], 2)
        answers[0]["image_sha256"] = "2"*64
        with self.assertRaises(ValueError):
            trial.compare(self.refs, self.answers, answers, trial.hn)


if __name__ == "__main__":
    unittest.main()
