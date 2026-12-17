"""CPU checks for the synthetic Reader benchmark export. No sibling checkout required."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from reader_fixture import MANIFEST, STRIPPED, UNTRIMMED, single_object, singleton
from reader_gateway import REVISIONS, validate_replay


class TestReaderFixture(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name)
        model, revision = next(iter(REVISIONS.items()))
        self.summary = dict(
            script_sha256=UNTRIMMED,
            input_sha256=hashlib.sha256(json.dumps([MANIFEST], sort_keys=True).encode()).hexdigest(),
            repo=model, revision=revision, prompt="OCR:", dtype="torch.bfloat16", seed=42,
            decode=dict(do_sample=False, max_new_tokens=256, use_cache=True),
            n=1, batches=1, batch_size=1, tokens=3, truncated=0)
        self.row = dict(MANIFEST, engine=model, revision=revision, hyp="ছবি", raw_hyp=" ছবি\n",
                        tokens=3, prompt_tokens=166, truncated=False)
        self.batch = dict(n=1, padded_input_width=166, tokens=3)

    def save(self):
        for name, data in [("summary.json", self.summary), ("predictions.jsonl", self.row), ("batches.jsonl", self.batch)]:
            (self.path / name).write_text(json.dumps(data) + "\n")

    def test_untrimmed_text_and_measured_usage(self):
        self.save()
        result = singleton(self.path)
        self.assertEqual(result["text"], " ছবি\n")
        self.assertEqual((result["prompt_tokens"], result["completion_tokens"]), (166, 3))

    def test_legacy_trim_requires_an_exact_match(self):
        self.save()
        original = self.path / "independent.json"
        item = singleton(self.path)
        original.write_text(json.dumps(item))
        self.summary["script_sha256"] = STRIPPED
        del self.row["raw_hyp"], self.row["prompt_tokens"]
        self.save()
        with self.assertRaises(AssertionError):
            singleton(self.path)
        with self.assertRaises(AssertionError):
            singleton(self.path, original)
        item["text"] = self.row["hyp"]
        original.write_text(json.dumps(item))
        self.assertEqual(singleton(self.path, original), item)

    def test_refuses_changed_provenance_or_usage(self):
        for target, field, change in [
            (self.summary, "input_sha256", "0" * 64), (self.summary, "batch_size", 2),
            (self.summary, "script_sha256", "0" * 64), (self.summary, "prompt", "changed"),
            (self.row, "engine", "other"), (self.row, "revision", "0" * 40),
            (self.row, "image_sha256", "0" * 64), (self.row, "truncated", True),
            (self.row, "prompt_tokens", 165), (self.row, "hyp", "changed"),
            (self.batch, "n", 2), (self.batch, "padded_input_width", 167), (self.batch, "tokens", 4),
        ]:
            with self.subTest(field=field):
                old = target[field]
                target[field] = change
                self.save()
                with self.assertRaises(AssertionError):
                    singleton(self.path)
                target[field] = old

    def test_rejects_ambiguous_or_malformed_replay(self):
        self.save()
        item = singleton(self.path)
        for changed in [dict(item, completion_tokens=True), dict(item, completion_tokens=257),
                        dict(item, prompt_tokens=0), dict(item, revision="0" * 40),
                        dict(item, text=None), dict(item, extra="unsafe")]:
            with self.assertRaises(AssertionError):
                validate_replay(changed)
        path = self.path / "replay.json"
        path.write_text('{"text":"a","text":"b"}')
        with self.assertRaises(AssertionError):
            single_object(path)


if __name__ == "__main__":
    unittest.main()
