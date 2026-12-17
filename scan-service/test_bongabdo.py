"""Check page assembly without any source images or transcripts."""
import tempfile
from pathlib import Path
import unittest

from eval import bongabdo as trial


class PageTrialTests(unittest.TestCase):
    def test_order_including_reuse_omissions_and_truncation(self):
        readings = {name: dict(hyp=text, truncated=name == "b")
                    for name, text in (("a", "৭"), ("b", "১২"), ("c", ""))}
        text, counts = trial.combine(["b", "c", "a", "a"], readings)
        self.assertEqual(text, "১২ ৭ ৭")
        self.assertEqual(dict(counts), dict(crops=4, empty_crops=1, truncated=1, pages_with_truncation=1))
        with self.assertRaises(KeyError):
            trial.combine(["absent"], readings)

    def test_empty_page_counts_all_deletions(self):
        hyp, stats = trial.combine([], {})
        counts = trial.measure(("শিল্প ৭", hyp))
        self.assertEqual(stats["crops"], 0)
        self.assertEqual(counts["empty_pages"], 1)
        self.assertEqual(counts["w_err"], 2)
        for key in ("cp", "g", "w"):
            self.assertEqual(counts[key + "_err"], counts[key + "_ref"])
        self.assertGreater(counts["cp_ref"], counts["g_ref"])

    def test_page_changes_retain_truncations(self):
        def pages(errors):
            return [(str(i), dict(g_ref=10, g_err=err, truncated=int(i == 2)))
                    for i, err in enumerate(errors)]
        result = trial.changes(pages([1, 2, 3]), pages([2, 2, 1]))
        self.assertEqual([result[k] for k in ("better", "tied", "worse")], [1, 1, 1])
        self.assertEqual((result["pages_with_cap"], result["cap_page_delta"]), (1, -2))
        self.assertEqual(len(result["paired_ger_delta_95"]), 2)

    def test_incomplete_dataset_or_mapping_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            with self.assertRaises(ValueError):
                trial.pages(src)
            (src / "crops").mkdir()
            (src / "crops/manifest.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "page order"):
                trial.read_stage(src)

    def test_only_the_paired_v1_and_mixed_settings(self):
        base = dict(repo=trial.bench.MODELS["v1"].repo, revision=trial.bench.MODELS["v1"].revision,
                    gpu="NVIDIA L40S", gpu_uuid="a", batch_size=8, text_attention="sdpa",
                    vision_attention="sdpa", mrope_section=[16, 24, 24], torch="2.8.0+cu128",
                    cuda="12.8", transformers="5.14.1", dtype="torch.bfloat16", prompt="OCR:",
                    decode=trial.bench.DECODE, script_sha256="s", input_sha256="t")
        candidate = dict(base, adapter_sha256=trial.MIXED)
        trial.check_pair(base, candidate)
        for edit in (dict(adapter_sha256=None), dict(batch_size=16), dict(gpu_uuid="b"),
                     dict(prompt=""), dict(transformers="other")):
            with self.assertRaises(ValueError):
                trial.check_pair(base, candidate | edit)
