"""Invented local fixtures only. No GPU or source images required."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import ocr_varlen as v


def answer(text):
    return dict(raw_hyp=text, hyp=text.strip(), tokens=4, truncated=False)


class Metrics(unittest.TestCase):
    def test_script_zero_value_exact_and_blank(self):
        refs = [dict(writer=str(i), ref=text) for i, text in enumerate(("০৪", "08", "কা ?", "গ"))]
        a = list(map(answer, ["04", "08", "কা?", "গ"]))
        b = list(map(answer, ["০৪", "8", "কা? ", ""]))
        baseline, before = v.quality(refs, a, "bn")
        metrics, after = v.quality(refs, b, "bn")
        self.assertEqual((baseline["exact"], baseline["digit_script_only"]), (3, 1))
        self.assertEqual((metrics["exact"], metrics["digit_errors"], metrics["digit_value_errors"]), (2, 1, 1))
        d = v.paired(before, after, "bn", features=[True, True, False, True])
        self.assertEqual((d["changed_raw"], d["changed_stripped"], d["changed_normalized"]), (4, 3, 3))
        self.assertEqual((d["changed_digits"], d["changed_script_only"], d["changed_values"]), (2, 1, 1))
        self.assertEqual((d["changed_blank"], d["gained"], d["lost"]), (1, 1, 2))
        self.assertEqual((d["between_g"], d["between_w"]), (4, 3))
        self.assertEqual(d["by_audit_projection"]["same"]["changed_raw"], 1)
        self.assertEqual(d["delta_pp"]["exact"], -25)
        self.assertEqual(d["paired_95_pp"]["draws"], 256)
        self.assertEqual(d["paired_95_pp"]["exact_omit_one"], [-200/3, 0])

    def test_raw_decimal_evidence_and_counter_change(self):
        refs = [dict(writer=i, ref="z") for i in range(4)]
        a = [answer("z") for _ in refs]
        b = deepcopy(a)
        b[0].update(tokens=256, truncated=True)
        b[1] = answer("<n2>z")
        _, left = v.quality(refs, a, "bn")
        scores, right = v.quality(refs, b, "bn")
        pair = v.paired(left, right, "bn")
        self.assertEqual(scores["invented_digits"], 1)
        self.assertEqual((scores["exact"], scores["exact_uncapped"]), (4, 3))
        self.assertEqual((pair["changed_raw"], pair["changed_normalized"], pair["changed_observable"]), (1, 0, 2))
        self.assertEqual((pair["changed_tokens"], pair["changed_cap"]), (1, 1))

    def test_print_clusters_and_script(self):
        refs = [dict(ref=f"০ x{i}") for i in range(32) for _ in range(4)]
        rows = [answer(r["ref"]) for r in refs]
        _, baseline = v.quality(refs, rows, "print")
        rows[0] = answer("0 x0")
        metrics, treatment = v.quality(refs, rows, "print")
        self.assertEqual((metrics["digit_script_only"], metrics["g_err"], metrics["w_err"]), (1, 1, 1))
        pair = v.paired(baseline, treatment, "print")
        self.assertEqual(pair["paired_95_pp"]["clusters"], 32)
        self.assertEqual(pair["paired_95_pp"]["draws"], 10000)
        self.assertEqual(pair["paired_95_pp"]["ger"][0], 0)
        self.assertEqual(pair, v.paired(baseline, treatment, "print"))

    def test_cluster_resampling_uses_denominators(self):
        groups = [(0, 0, 0, 10, 4, 2)]*3 + [(1, 1, -1, 1, 1, 1)]
        self.assertEqual(v.changes(groups), (100/31, 100/13, -100/7))
        limits = v.sensitivity(groups, "bn")
        self.assertEqual(limits["ger_omit_one"], [0, 100/21])
        self.assertEqual(limits["wer_omit_one"], [0, 100/9])


class Sweep(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = v.ocr.bench.MODELS["v1"]
        self.refs = [dict(ref="test", writer=i % 4) for i in range(5)]
        self.inputs = [dict(id=str(i), img=str(i)+".jpg", image_sha256=str(i)*64) for i in range(5)]
        self.proof = dict(revision=self.source.revision, seed=42, torch="torch", cuda="cuda", transformers="tr",
                          gpu="test", gpu_uuid="test", dtype="torch.bfloat16")
        proof = dict(self.proof, model="v1", config_sha256=v.runner.CONFIG["v1"], snapshot_sha256=self.source.digest,
                     n=5, batch_size=2, limit=None, input_sha256=v.sha256(v.canonical(self.inputs)).hexdigest())
        self.path = self.root / (v.PREFIX + "bn-audit") / "audit.json"
        self.path.parent.mkdir()
        item = dict(proof=proof, elapsed_seconds=2., feature_sha256=dict(stock="a"*64, packed="b"*64),
                    images=[dict(index=i, grid=[1, 2, 2*(i+1)], values=1024*(i+1), changed=int(i == 0),
                                 changed_pct=100/1024 if i == 0 else 0, max_abs=0., rms=0., cosine=1.)
                            for i in range(5)],
                    batches=[dict(n=n, probes=p, patches=count, seconds=dict(stock=.2, packed=.1))
                             for n, p, count in ((2, 2, 12), (2, 2, 28), (1, 0, 20))])
        self.path.write_text(json.dumps(item))
        self.enterContext(patch.dict(v.AUDITS, bn=v.runner.digest(self.path)))
        self.enterContext(patch.dict(v.SETS, bn=(5, 4, 60, 12)))
        self.enterContext(patch.object(v.previous, "data", return_value=(self.refs, self.inputs, 2, self.source)))
        self.report, self.bound, self.lengths, _ = self.audit()

    def audit(self):
        return v.audit(self.path, "bn", self.inputs, 2, self.source, self.proof)

    def trial(self, mode, sweep):
        folder = self.root / (v.PREFIX + f"bn-{sweep}-{mode}")
        folder.mkdir()
        i = v.MODES.index(mode)
        stamp = 1+i if sweep == 1 else 8-i
        graph, packed = i >= 2, i % 2 == 1
        output = [dict(x, engine=self.source.repo, revision=self.source.revision, **answer("test"),
                       prompt_tokens=14+j) for j, x in enumerate(self.inputs)]
        if packed:
            output[0].update(answer("text"))
        batches = [dict(n=n, tokens=n*4, padded_input_width=width, seconds=1. if packed else 2., generate_seconds=.5)
                   for n, width in ((2, 15), (2, 17), (1, 18))]
        meta = dict(**self.proof, timestamp=f"2026-12-17T00:00:0{stamp}+00:00", script_sha256=v.ocr.UNTRIMMED,
                    input_sha256=self.bound["input_sha256"], repo=self.source.repo, prompt=v.ocr.bench.PROMPT,
                    text_attention="sdpa", vision_attention=v.runner.KERNEL if packed else "sdpa",
                    mrope_section=[16, 24, 24], decode=v.ocr.bench.DECODE, batch_size=2,
                    warmup=batches[0], load_seconds=2., peak_allocated_mib=3., peak_reserved_mib=5.,
                    empty=0, truncated=0, **v.ocr.bench.summarize(batches))
        if packed:
            meta["vision_varlen"] = dict(self.bound, decode_strategy="graph" if graph else "dynamic")
        if graph:
            meta["decode_experiment"] = dict(strategy="graph", cache_floor=512, script_sha256=v.ocr.GRAPH_RUNNER,
                                             captures=2, replays=8)
        (folder / "summary.json").write_text(json.dumps(meta))
        for name, rows in (("predictions", output), ("batches", batches)):
            (folder / (name + ".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows))
        return folder

    def test_controls_reverse_sweeps_and_matched_rates(self):
        for mode in v.MODES:
            for sweep in (1, 2):
                self.trial(mode, sweep)
        result = v.score(None, "bn", self.root, self.proof)
        comparisons = result["comparisons"]
        self.assertEqual(self.report["changed_images"], 1)
        self.assertEqual(self.bound["counts"], dict(forwards=4, images=7, calls=108, patches=72))
        self.assertEqual(comparisons["fused_vs_dynamic"]["observed_ratio"], 2)
        self.assertIsNone(comparisons["fused_vs_dynamic"]["matched_ratio"])
        self.assertEqual(comparisons["fgraph_vs_fused"]["matched_ratio"], 1)
        self.assertEqual(comparisons["fgraph_vs_graph"]["sweeps"][0]["lost"], 1)
        self.assertEqual(result["runs"]["fgraph"]["trials"][0]["replays"], 8)
        self.assertNotIn('"test"', json.dumps(result))
        result["runs"]["graph"]["trials"].reverse()
        with self.assertRaises(ValueError):
            v.order(result["runs"])

    def test_reject_unpinned_audit_runtime_or_coverage(self):
        with self.assertRaisesRegex(ValueError, "Runtime"):
            self.proof["gpu_uuid"] = "other"
            self.audit()
        self.proof["gpu_uuid"] = "test"
        self.path.write_bytes(self.path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "digest"):
            self.audit()
        item = json.loads(self.path.read_bytes())
        item["batches"][1]["probes"] = 1
        self.path.write_text(json.dumps(item))
        with patch.dict(v.AUDITS, bn=v.runner.digest(self.path)), self.assertRaisesRegex(ValueError, "Incomplete"):
            self.audit()

    def test_reject_arm_counters_and_metadata(self):
        folder = self.trial("fgraph", 1)
        path = folder / "summary.json"
        meta = json.loads(path.read_bytes())
        for keys, value in [(("vision_varlen", "counts", "calls"), 107), (("decode_experiment", "captures"), 3),
                            (("vision_varlen", "audit_sha256"), "f"*64), (("vision_attention",), "sdpa"),
                            (("peak_reserved_mib",), -1), (("warmup", "tokens"), 3),
                            (("text_attention",), "eager"), (("adapter_sha256",), "c"*64)]:
            broken = deepcopy(meta)
            target = broken
            for key in keys[:-1]:
                target = target[key]
            target[keys[-1]] = value
            path.write_text(json.dumps(broken))
            with self.assertRaises(ValueError):
                v.load(folder, "fgraph", self.inputs, self.bound, self.lengths)
        path.write_text(json.dumps(meta))
        for other in ("dynamic", "graph", "fused"):
            with self.assertRaises(ValueError):
                v.load(folder, other, self.inputs, self.bound, self.lengths)

    def test_reject_reading_drift_and_unexpected_lengths(self):
        folder = self.trial("dynamic", 1)
        path = folder / "predictions.jsonl"
        items = v.ocr.read_rows(path)
        for change in (dict(id="bad"), dict(prompt_tokens=13), dict(truncated=True), dict(tokens=0),
                       dict(hyp="wrong"), dict(unexpected=1)):
            bad = deepcopy(items)
            bad[0].update(change)
            path.write_text("".join(json.dumps(r)+"\n" for r in bad))
            with self.assertRaises(ValueError):
                v.load(folder, "dynamic", self.inputs, self.bound, self.lengths)


if __name__ == "__main__":
    unittest.main()
