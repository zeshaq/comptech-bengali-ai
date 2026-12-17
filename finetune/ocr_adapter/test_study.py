"""CPU-only evidence tests using invented inputs and training reports."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import study


GPU = "12345678-1234-1234-1234-123456789abc"
ADAPTER = "a" * 64
DEVICE = dict(study.RUNTIME, gpu_uuid=GPU, peak_allocated_mib=12.0, peak_reserved_mib=16.0)


def training(variant="paired10", model="base", size="small"):
    parent = study.bench.MODELS[model]
    fields, vision = variant == "fields11", variant == "vision12"
    examples, steps = (5105, 1278) if size == "small" else (15492, 3874)
    report = dict(DEVICE, base_revision=parent.revision, repository=parent.repo, adapter_sha256=ADAPTER,
                  seed=1217, batch=8, epochs=2, examples=examples, steps=steps, rank=16, lr=0.0002,
                  trainable=3096576 if vision else 2506752, seconds=100., examples_per_second=examples / 50,
                  scripts={"train.py": study.TRAINERS[variant], "adapter.py": study.VISION if vision else study.TEXT,
                           "bench_ocr.py": study.UNTRIMMED},
                  sources=[["bps", "train", study.BPS, "dev", study.DEV["bps"]],
                           ["bn", "rehearsal/train", study.BN[size], "rehearsal/val", study.DEV["bn"]],
                           ["paper", "paper/train", study.FIELDS if fields else study.PAPER,
                            "paper/dev", study.DEV["paper"]]],
                  metrics=[dict(epoch=i, targets=90000, train_nll=.4, paper_targets=256 if fields else 512,
                                dev_nll=dict(bps=.2, bn=.3, paper=.01)) for i in (1, 2)])
    if vision:
        report["vision_tail"] = True
    return report


def serial_report():
    def phase(images, batches, peak):
        return dict(images=images, batches=batches, peak_batch_bytes=peak,
                    encoder_threads=4, encode_seconds=7., wait_seconds=7.1)
    pipeline = dict(mode="serial", script_sha256=study.SERIAL, torch_threads=4,
                    omp_threads="4", tokenizer_parallelism=None)
    timing = dict(process_peak_rss_kib=1024, order_sha256=study.SERIAL_ORDER, phases=dict(
        train=phase(30984, 3874, 44153952), dev=phase(1992, 252, 40764128)))
    return dict(training("fields11", "base", "full"), input_pipeline=pipeline, input_timing=timing)


def write_run(folder, items, answers, *, adapter=None, gpu=GPU):
    parent = study.bench.MODELS["base"]
    rows = [dict(r, engine=parent.repo, revision=parent.revision, raw_hyp=s, hyp=s.strip(),
                 tokens=2 if s else 1, truncated=False, prompt_tokens=5)
            for r, s in zip(items, answers, strict=True)]
    batches = []
    for i in range(0, len(rows), 8):
        group = rows[i:i+8]
        batches.append(dict(n=len(group), padded_input_width=5, tokens=sum(r["tokens"] for r in group),
                            seconds=.3, generate_seconds=.2))
    meta = dict(DEVICE, **study.bench.summarize(batches), script_sha256=study.UNTRIMMED,
                repo=parent.repo, revision=parent.revision, seed=42, batch_size=8, prompt="OCR:",
                decode=study.bench.DECODE, dtype="torch.bfloat16", load_seconds=.5, warmup=batches[0],
                empty=sum(not r["hyp"] for r in rows), truncated=0,
                input_sha256=sha256(json.dumps(items, sort_keys=True).encode()).hexdigest(),
                text_attention="sdpa", vision_attention="sdpa", mrope_section=[16, 24, 24])
    meta["gpu_uuid"] = gpu
    if adapter:
        meta["adapter_sha256"] = adapter
    folder.mkdir(exist_ok=True)
    for name, values in (("batches", batches), ("predictions", rows)):
        (folder / (name + ".jsonl")).write_text("".join(json.dumps(x) + "\n" for x in values))
    (folder / "summary.json").write_text(json.dumps(meta))
    return meta


class StudyTests(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.root = Path(home.name)
        self.report = self.root / "training.json"

    def validate(self, report, variant="paired10", model="base", size="small", sha=ADAPTER):
        self.report.write_text(json.dumps(report))
        return study.training_report(variant, model, size, self.report, sha)

    def test_parent_study_and_size(self):
        for model in ("base", "v1"):
            self.assertIsNone(study.training_report("stock", model, "stock", None, None))
            for variant in ("paired10", "fields11", "vision12"):
                for size in ("small", "full"):
                    with self.subTest(model=model, variant=variant, size=size):
                        args = training(variant, model, size), variant, model, size
                        if model == "v1" and variant == "vision12":
                            with self.assertRaises(ValueError):
                                self.validate(*args)
                        else:
                            result = self.validate(*args)
                            self.assertNotIn(GPU, json.dumps(result))
                            self.assertEqual(result.get("vision_tail", False), variant == "vision12")
        for key, value in (("variant", "unknown"), ("variant", "stock"), ("model", "unknown"),
                           ("size", "stock"), ("sha", None), ("sha", "b" * 64)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate(training(), **{key: value})

    def test_mismatched_receipts(self):
        for keys, value in (
            (("sources", 1, 4), "f" * 64), (("sources", 0, 2), "e" * 64),
            (("sources", 2, 2), study.FIELDS), (("scripts", "train.py"), study.TRAINERS["fields11"]),
            (("gpu_uuid",), ""), (("gpu",), "other"), (("base_revision",), "wrong"),
            (("metrics",), []), (("metrics", 1, "epoch"), 1), (("metrics", 0, "targets"), 0),
            (("metrics", 1, "train_nll"), float("nan")), (("metrics", 1, "targets"), 90111),
            (("metrics", 0, "paper_targets"), 256), (("metrics", 1, "dev_nll", "bn"), float("inf")),
            (("metrics", 0, "dev_nll", "bps"), True), (("metrics", 1, "extra"), "private"),
            (("rank",), 0), (("lr",), .1), (("trainable",), 3096576), (("steps",), 1000),
            (("vision_tail",), False), (("seconds",), 2), (("peak_reserved_mib",), 1),
        ):
            report = item = training()
            for key in keys[:-1]:
                item = item[key]
            item[keys[-1]] = value
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                self.validate(report)
        with self.assertRaises(ValueError):
            self.validate(dict(training("vision12"), vision_tail=1), "vision12")

    def test_serial_only_for_full_base_fields(self):
        serial = serial_report()
        self.assertTrue(self.validate(serial, "fields11", "base", "full")["serial"])
        unexpected = dict(training(), input_pipeline=serial["input_pipeline"], input_timing=serial["input_timing"])
        with self.assertRaises(ValueError):
            self.validate(unexpected)
        for changes in (dict(input_timing=dict(serial["input_timing"], order_sha256=ADAPTER)),
                        dict(input_pipeline=dict(serial["input_pipeline"], mode="prefetch"))):
            with self.assertRaises(ValueError):
                self.validate(dict(serial, **changes), "fields11", "base", "full")
        del serial["input_timing"]
        with self.assertRaises(ValueError):
            self.validate(serial, "fields11", "base", "full")

    def test_run_identity_runtime_and_blinding(self):
        items = [dict(id="demo", image_sha256="b" * 64)]
        report = write_run(self.root, items, ["sample"], adapter=ADAPTER)
        study.inference(self.root, items, "base", ADAPTER)
        for model, sha in (("v1", ADAPTER), ("base", "c" * 64), ("base", None)):
            with self.assertRaises(ValueError):
                study.inference(self.root, items, model, sha)
        for key, bad in (("batch_size", 1), ("transformers", "other"), ("vision_attention", "other"),
                         ("seed", 1), ("warmup", {}), ("tokens", 10), ("decode_experiment", {})):
            (self.root / "summary.json").write_text(json.dumps(dict(report, **{key: bad})))
            with self.subTest(key=key), self.assertRaises(ValueError):
                study.inference(self.root, items, "base", ADAPTER)
        (self.root / "summary.json").write_text(json.dumps(report))
        path = self.root / "predictions.jsonl"
        original = path.read_text()
        for bad in ('{"tokens": 2,' + original[1:], '{"ref": "unblinded",' + original[1:]):
            path.write_text(bad)
            with self.assertRaises(ValueError):
                study.inference(self.root, items, "base", ADAPTER)

    def test_wrong_or_missing_manifests(self):
        with self.assertRaisesRegex(ValueError, "five runs"):
            study.verify("stock", "base", "stock", {}, {})
        (self.root / "manifest.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "manifest"):
            study.manifest(self.root, study.DEV["bn"])
        with self.assertRaisesRegex(ValueError, "wording pool"):
            study.wording_pools(dict(small=self.root), [])
        with patch.object(study.field_contrast, "build", return_value=[]), self.assertRaises(ValueError):
            study.matched_fields()

    def test_complete_arm_and_common_wording_groups(self):
        bn = [dict(id=str(i), writer=str(i % 4), ref=s)
              for i, s in enumerate(["a"] * 23 + ["b"] * 31 + ["c"] * 445)]
        data = dict(bn=bn, bps=[dict(id="d", ref="d", writer="1")],
                    paper=[dict(id="n", ref="", split="negative")],
                    print=[dict(id="p", ref="০৩", split="dev")])
        paths = {key: self.root / key for key in (*data, "contrast")}
        for key, rows in data.items():
            write_run(paths[key], rows, [r["ref"] for r in rows])
        labels = [("rule", "x", mode) for mode in ("blank", "normal", "faint", "small")]
        inputs = [dict(id=mode) for _, _, mode in labels]
        write_run(paths["contrast"], inputs, ["", "x", "", "y"])
        manifests = dict(data, small="", full="")
        pools = dict(small={"a"}, full={"a", "b"})
        with patch.object(study, "manifest", side_effect=lambda rows, _: rows), \
                patch.object(study, "wording_pools", return_value=pools), \
                patch.object(study, "matched_fields", return_value=(inputs, labels)):
            result = study.verify("stock", "base", "stock", paths, manifests)
            self.assertNotIn(GPU, json.dumps(result))
            self.assertEqual(result["bn"]["wording"]["shared"]["lines"], 54)
            self.assertEqual(result["bn"]["wording_by_pool"]["full_only"]["exact"], 31)
            self.assertEqual(result["bn"]["wording_by_pool"]["neither"]["lines"], 445)
            self.assertEqual(result["contrast"]["paired"]["faint_lost_to_empty"], 1)
            self.assertEqual(result["contrast"]["paired"]["small_lost_exact"], 1)
            self.assertEqual(result["paper"]["nonempty"], 0)
            write_run(paths["print"], data["print"], ["০৩"], gpu=GPU.replace("abc", "abd"))
            with self.assertRaisesRegex(ValueError, "different GPU"):
                study.verify("stock", "base", "stock", paths, manifests)


if __name__ == "__main__":
    unittest.main()
