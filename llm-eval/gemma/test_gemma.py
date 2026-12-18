"""CPU tests. Run python3 -m unittest discover -s llm-eval/gemma."""

import hashlib
import io
import json
import tempfile
import unittest
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import cases
import run
import snapshot
from inference import EOS, SCHEMA, Vllm, decode
from run import main, prompt_ids
from score import (INPUTS, SCORER, case_fingerprint, comparison_key, decoding, fingerprint, gpu_samples,
                   receipt_score, rescore, span, summarize, wording_score)


def gold(case):
    return json.dumps(dict(zip(cases.FIELDS, case.reference)), ensure_ascii=False)


class ReceiptTests(unittest.TestCase):
    full, missing = cases.smoke()

    def test_all_references_grounded_and_frozen_split_disjoint(self):
        dev = cases.development()
        test = cases.evaluation()
        self.assertEqual(len(test), 48)
        roles = cases.role_test()
        self.assertEqual(len(roles), 64)
        self.assertEqual(len({case.key for case in roles}), len(roles))
        self.assertTrue(all(case.prompt == cases.EXTRACT + case.source for case in roles))
        test += roles
        local = cases.field_dev()
        self.assertEqual(len(local), 32)
        self.assertEqual(len({case.key for case in local}), len(local))
        self.assertTrue(all(case.prompt == cases.EXTRACT + case.source for case in local))
        dev += local
        heldout = cases.field_test()
        self.assertEqual(len(heldout), 64)
        self.assertEqual(len({case.key for case in heldout}), len(heldout))
        self.assertTrue(all(case.prompt == cases.EXTRACT + case.source for case in heldout))
        test += heldout
        self.assertEqual(len({case.source for case in dev + test}), len(dev + test))
        for case in dev + test:
            self.assertTrue(case.prompt.endswith(case.source))
            counts, evidence = receipt_score(case, gold(case))
            self.assertEqual(counts["exact"], 1)
            for field, expected in zip(cases.FIELDS, case.reference):
                location = evidence[field]["span"]
                if expected is None:
                    self.assertIsNone(location)
                else:
                    self.assertEqual(case.source[slice(*location)], expected)

    def test_prompt_trials_have_the_same_inputs_and_targets(self):
        self.assertEqual(set(cases.SPLITS), set(INPUTS))
        for variant in (cases.date_development(), cases.role_development()):
            for original, trial in zip(cases.development(), variant, strict=True):
                self.assertTrue(trial.prompt.endswith(original.prompt))
                self.assertEqual(original, replace(trial, prompt=original.prompt))

    def test_load_test_replays_only_development(self):
        rows = cases.load_test()
        self.assertEqual(len({case.key for case in rows}), 320)
        self.assertEqual([case.prompt for case in rows], [case.prompt for case in cases.development()] * 20)

    def test_strict_json(self):
        valid = gold(self.missing)
        for text in ("\x60\x60\x60json\n" + valid + "\n\x60\x60\x60", valid + " trailing", valid + valid,
                     "\u00a0" + valid, valid.replace("null", "NaN"), valid.replace("null", "Infinity"),
                     valid[:-1] + ', "তারিখ":null}', "[" * 1200):
            counts, evidence = receipt_score(self.missing, text)
            self.assertEqual(counts["invalid_json"], 1)
            self.assertEqual(counts["exact"], 0)
            self.assertFalse(evidence)

    def test_schema(self):
        valid = gold(self.full)
        for text in ("[]", "false", "{}", valid[:-1] + ', "extra":null}',
                     valid.replace('"ক১২৩"', '""'), valid.replace('"ক১২৩"', '123'),
                     valid.replace('"ক১২৩"', '[42]'), valid.replace('"ক১২৩"', '"  "')):
            counts, _ = receipt_score(self.full, text)
            self.assertEqual(counts["invalid_schema"], 1)
            self.assertEqual(counts["exact"], 0)

    def test_grounding_and_correctness_are_separate(self):
        text = gold(self.full).replace("৭৫০ টাকা", "৫০ টাকা")
        counts, _ = receipt_score(self.full, text)
        self.assertEqual((counts["grounded"], counts["wrong_value"], counts["exact"]), (1, 1, 0))
        counts, evidence = receipt_score(self.missing, gold(self.missing).replace("null", '"null"'))
        self.assertEqual(counts["false_fill"], 1)
        self.assertEqual(counts["grounded"], 0)
        self.assertIsNone(evidence["তারিখ"]["span"])

    def test_offsets_ambiguity_and_no_normalization(self):
        self.assertEqual(span("🧾মোট ৭৫ টাকা", "৭৫"), [5, 7])
        self.assertIsNone(span("১২১২১", "১২১"))
        self.assertIsNone(span("৭৫  টাকা", "৭৫ টাকা"))
        self.assertIsNone(span("৭৫ টাকা", "75 টাকা"))

    def test_truncated_generation_fails(self):
        counts, _ = receipt_score(self.full, gold(self.full), stopped=False)
        self.assertEqual(counts["exact"], 0)

    def test_summary(self):
        rows = [{"key": c.key, "text": gold(c), "tokens": 10, "stopped": True} for c in cases.smoke()]
        saved = io.StringIO()
        stats = summarize("smoke", [{"seconds": 0.5, "rows": rows}], saved)
        self.assertEqual(stats["counts"]["exact_value"], 5)
        self.assertEqual(stats["counts"]["correct_null"], 1)
        self.assertEqual(stats["generated_tokens_per_second"], 40)
        self.assertEqual(len(saved.getvalue().splitlines()), 2)
        for bad in (rows[:1], rows[::-1], rows * 2):
            with self.assertRaises(ValueError):
                summarize("smoke", [{"seconds": 0.5, "rows": bad}])

    def test_separate_wording(self):
        self.assertEqual(len(cases.wording()), 45)
        self.assertEqual(wording_score("খালার গোসল")["bd_hit"], 1)
        self.assertEqual(wording_score("জলপাই, স্নানের পরে")["alternate_hit"], 1)
        self.assertEqual(wording_score("জলপাই, লুচি")["alternate_hit"], 0)

    def test_rescore_requires_complete_matching_run(self):
        items = cases.smoke()
        batch = {"seconds": 0.5, "rows": [
            {"key": c.key, "text": gold(c), "tokens": 10, "stopped": True} for c in items]}
        repo, revision, digest = snapshot.CHECKPOINTS["bangla"]
        manifest = {
            "started": "2026-12-17T00:00:00+00:00", "code": "a" * 40,
            "repository": repo, "revision": revision, "file_digest": digest,
            "scorer": SCORER, "batch_size": 2, "engine": "transformers", "cuda": "12.8",
            "gpus": ["L40S", "L40S"],
            "packages": dict.fromkeys(("torch", "tokenizers", "transformers",
                                      "compressed-tensors", "accelerate"), "1.0"),
            "decoding": decoding(["smoke"]),
            "splits": {"smoke": {"cases": case_fingerprint(items), "input_ids": INPUTS["smoke"]}},
        }
        summary = {"ended": "2026-12-17T00:01:00+00:00", "load_seconds": 1, "warmup_seconds": 2,
                   "splits": {"smoke": summarize("smoke", [batch])}}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "settings.json").write_text(json.dumps(manifest))
            (root / "smoke.jsonl").write_text(json.dumps(batch))
            with self.assertRaises(FileNotFoundError):
                rescore(root)
            (root / "summary.json").write_text(json.dumps(summary))
            self.assertEqual(rescore(root)[1], summary["splits"])
            for change in ({"batch_size": 1}, {"batch_size": True}, {"revision": "x" * 40},
                           {"engine": "different"}, {"packages": {}}, {"file_digest": None},
                           {"gpus": []}, {"gpus": ["L40S"]}, {"cuda": None},
                           {"splits": {"smoke": {"cases": case_fingerprint(items)}}},
                           {"decoding": decoding(["dev"])}):
                (root / "settings.json").write_text(json.dumps(manifest | change))
                with self.assertRaises(ValueError):
                    rescore(root)
            (root / "settings.json").write_text(json.dumps(manifest))
            modified = [replace(self.full, prompt="different"), self.missing]
            with patch.dict(cases.SPLITS, {"smoke": lambda: modified}):
                with self.assertRaisesRegex(ValueError, "split has changed"):
                    rescore(root)
            batch["rows"][1]["text"] = "bad"
            (root / "smoke.jsonl").write_text(json.dumps(batch))
            with self.assertRaisesRegex(ValueError, "scores differ"):
                rescore(root)
            summary["splits"].clear()
            (root / "summary.json").write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                rescore(root)

    def test_comparison_requires_code_runtime_and_split_order_parity(self):
        manifest = {"code": "a" * 40, "engine": "vllm", "batch_size": 4, "cuda": "13.2",
                    "packages": {"vllm": "0.35.0"}, "gpus": ["L40S", "L40S"],
                    "splits": {"dev": {}, "receipts": {}}, "decoding": decoding(["dev", "receipts"])}
        key = comparison_key(manifest)
        for change in ({"code": "b" * 40}, {"splits": {"receipts": {}, "dev": {}}},
                       {"engine": "transformers"}, {"engine_options": {"cuda_graphs": True}},
                       {"gpus": ["L40S"]}, {"batch_size": 1}):
            self.assertNotEqual(key, comparison_key(manifest | change))

    def test_invalid_measurements(self):
        rows = [{"key": c.key, "text": gold(c), "tokens": 10, "stopped": True} for c in cases.smoke()]
        for seconds in (False, True, 0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                summarize("smoke", [{"seconds": seconds, "rows": rows}])
        for bad in (True, 0, -1, 10.5, 129, 9999):
            rows[0]["tokens"] = bad
            with self.assertRaises(ValueError):
                summarize("smoke", [{"seconds": 1, "rows": rows}])

    def test_gpu_samples_follow_device_identity_and_report_no_uuids(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = {"gpus": ["L40S", "L40S"]}
            (root / "image").write_text("test/image@sha256:" + "0" * 64)
            (root / "inventory.csv").write_text(
                "uuid, name, driver_version\nGPU-B, L40S, 580\nGPU-A, L40S, 580\n")
            sample = "time, GPU-A, 200, 100, 210\n"
            (root / "gpu.csv").write_text(sample)
            with self.assertRaisesRegex(ValueError, "missing GPU"):
                gpu_samples(root, manifest)
            (root / "gpu.csv").write_text(sample + "time, GPU-B, 100, 80, 200\n" + sample)
            _, stats = gpu_samples(root, manifest)
            self.assertEqual(stats["sampled_peak_MiB"], [100, 200])
            self.assertNotIn("GPU-A", json.dumps(stats))
            (root / "gpu.csv").write_text(sample.replace("GPU-A", "GPU-C"))
            with self.assertRaisesRegex(ValueError, "unexpected GPU"):
                gpu_samples(root, manifest)


class LoaderTests(unittest.TestCase):
    def test_offline_runner_preserves_original_outputs_and_round_trips(self):
        items = cases.smoke()
        tokenizer = Mock(pad_token_id=0)
        tokenizer.apply_chat_template.side_effect = [
            {"input_ids": [10]}, {"input_ids": [11]}, {"input_ids": [12]}]
        tokenizer.decode.side_effect = [gold(case) for case in items]
        transformers = Mock()
        transformers.AutoTokenizer.from_pretrained.return_value = tokenizer
        torch = Mock()
        torch.cuda.device_count.return_value = 2
        torch.cuda.get_device_name.return_value = "L40S"
        torch.version.cuda = "12.8"
        engine = Mock()
        engine.generate.side_effect = [[[20, 1]], [[21, 1], [22, 106]]]
        engine.peaks.return_value = [100, 120]
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict("sys.modules", {"torch": torch, "transformers": transformers}),
            patch.dict(run.ENGINES, {"transformers": Mock(return_value=engine)}),
            patch.dict(INPUTS, {"smoke": fingerprint([[10], [11]])}),
            patch("run.verify"),
            patch("run.version", return_value="1.0"),
            patch("sys.stdout", io.StringIO()),
        ):
            out = Path(temp) / "fresh"
            args = Namespace(checkpoint="bangla", engine="transformers", splits=["smoke"],
                             commit="a" * 40, manifest=Path("meta"), snapshot=Path("model"),
                             batch_size=2, output=out, guided=False, cuda_graphs=False, memory_fraction=0.90)
            run.run(args)
            self.assertEqual(rescore(out)[1]["smoke"]["counts"]["exact"], 2)
            self.assertEqual(engine.generate.call_args_list[0].args, ([[12]], 8))
            self.assertEqual(engine.generate.call_args_list[1].args, ([[10], [11]], 128))
            original = (out / "smoke.jsonl").read_bytes()
            with self.assertRaises(FileExistsError):
                run.run(args)
            self.assertEqual((out / "smoke.jsonl").read_bytes(), original)

    def test_vllm_engine_configuration(self):
        runtime = Mock()
        with patch.dict("sys.modules", {"vllm": runtime}):
            Vllm("/model", 1, 4)
            kwargs = runtime.LLM.call_args.kwargs
            self.assertTrue(kwargs["enforce_eager"])
            self.assertFalse(kwargs["trust_remote_code"])
            self.assertEqual(kwargs["gpu_memory_utilization"], 0.90)
            self.assertEqual(kwargs["max_num_seqs"], 4)
            self.assertNotIn("compilation_config", kwargs)
            Vllm("/model", 2, 8, cuda_graphs=True, memory_fraction=0.82)
            kwargs = runtime.LLM.call_args.kwargs
            self.assertFalse(kwargs["enforce_eager"])
            self.assertEqual(kwargs["tensor_parallel_size"], 2)
            self.assertEqual(kwargs["gpu_memory_utilization"], 0.82)
            self.assertEqual(kwargs["compilation_config"]["cudagraph_mode"], "FULL_DECODE_ONLY")

    def test_guided_decoding_is_development_only(self):
        self.assertEqual(SCHEMA["required"], list(cases.FIELDS))
        self.assertFalse(SCHEMA["additionalProperties"])
        args = ["run.py", "--checkpoint", "bangla", "--snapshot", "model", "--manifest", "meta",
                "--output", "out", "--commit", "0" * 40, "--guided", "--engine", "vllm", "--splits"]
        with patch("run.run") as execute:
            with patch("sys.argv", args + ["dev"]):
                main()
                self.assertTrue(execute.call_args.args[0].guided)
            for split in ("smoke", "receipts", "wording"):
                with patch("sys.argv", args + [split]), patch("sys.stderr", io.StringIO()):
                    with self.assertRaises(SystemExit):
                        main()
            self.assertEqual(execute.call_count, 1)

    def test_only_user_prompt_is_tokenized(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = {"input_ids": [2, 99]}
        self.assertEqual(prompt_ids(tokenizer, "বাংলা"), [2, 99])
        tokenizer.apply_chat_template.assert_called_once_with(
            [{"role": "user", "content": "বাংলা"}], tokenize=True, enable_thinking=False,
            add_generation_prompt=True, return_dict=True,
        )

    def test_only_stop_and_padding_are_removed(self):
        tokenizer = Mock()
        tokenizer.decode.return_value = "fake"
        for stop in EOS:
            row = decode(tokenizer, "case", [100, 101, stop, 0, 0])
            tokenizer.decode.assert_called_with([100, 101], skip_special_tokens=False,
                                                clean_up_tokenization_spaces=False)
            self.assertEqual(row["tokens"], 3)
            self.assertTrue(row["stopped"])
        self.assertFalse(decode(tokenizer, "case", [100, 101])["stopped"])

    def test_pinned_snapshot(self):
        data = b"abc"
        sha = hashlib.sha256(data).hexdigest()
        blob = hashlib.sha1(b"blob 3\0abc").hexdigest()
        files = {"config.json": (3, blob), "model.safetensors": (3, sha)}
        metadata = {"id": "example", "sha": "123", "siblings": [
            {"rfilename": "config.json", "size": 3, "blobId": blob},
            {"rfilename": "model.safetensors", "size": 3, "lfs": {"sha256": sha}},
        ]}
        with tempfile.TemporaryDirectory() as temp, patch.dict(
                snapshot.CHECKPOINTS, {"example": ("example", "123", fingerprint(files))}):
            folder = Path(temp) / "weights"
            folder.mkdir()
            for name in files:
                (folder / name).write_bytes(data)
            manifest = Path(temp) / "manifest.json"
            manifest.write_text(json.dumps(metadata))
            snapshot.verify("example", manifest, folder)
            with self.assertRaises(ValueError):
                snapshot.verify("base", manifest, folder)
            for name in files:
                (folder / name).write_bytes(b"abd")
                with self.assertRaises(ValueError):
                    snapshot.verify("example", manifest, folder)
                (folder / name).write_bytes(data)
            (folder / "model.py").touch()
            with self.assertRaises(ValueError):
                snapshot.verify("example", manifest, folder)
