"""CPU tests. Run python3 -m unittest discover -s llm-eval/gemma."""

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cases
import snapshot
from inference import EOS, decode
from run import prompt_ids
from score import fingerprint, receipt_score, span, summarize, wording_score


def gold(case):
    return json.dumps(dict(zip(cases.FIELDS, case.reference)), ensure_ascii=False)


class ReceiptTests(unittest.TestCase):
    full, missing = cases.smoke()

    def test_all_references_grounded_and_frozen_split_disjoint(self):
        dev = cases.development()
        test = cases.evaluation()
        self.assertEqual(len(test), 48)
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


class LoaderTests(unittest.TestCase):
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
