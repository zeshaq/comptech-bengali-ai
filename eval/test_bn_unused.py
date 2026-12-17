"""CPU-only checks on invented text and mock benchmark records. No model imports."""
from datetime import datetime, timedelta
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import bn_unused as prep
import bn_unused_score as study


class SelectionTests(unittest.TestCase):
    def test_reject_physical_source_and_reused_writer_alias(self):
        scans = {"1_1", "1_2", "2_1", "3_1", "4_1", "5_1", "01_3", "4_2"}
        with patch.dict(prep.integrity.SHIFTED, {"1_1": "4_1"}, clear=True):
            new, used = prep.fresh_pages(scans, {"1_1"}, {"2_1"}, {"3_1"})
        self.assertEqual(new, ["5_1"])
        self.assertIn("4_1", used)
        with self.assertRaises(ValueError):
            prep.fresh_pages(scans, {"1_1"}, {"1_1"}, set())

    def test_cross_line_windows_but_never_cross_page_boundaries(self):
        old = [{2: "পথ আরও রঙিন।", 1: "“আমার” লাল"}, {1: "new page here"}]
        known = prep.phrases(old)
        candidate = {1: "extra আমার লাল পথ", 2: "আরও রঙিন, শেষে", 3: "ঘুড়ির ভেলা"}
        self.assertEqual(prep.exclude(candidate, known), {1, 2})
        self.assertEqual(prep.exclude({1: "লাল, পথ", 2: "।"}, known), {1, 2})
        self.assertFalse(prep.exclude({1: "আরও রঙিন new page here"}, known))
        self.assertNotEqual(prep.wording("০৩"), prep.wording("03"))

    def test_annotation_alignment_and_strict_order(self):
        node = ("<object><bndbox><xmin>10</xmin><ymin>5</ymin>"
                "<xmax>90</xmax><ymax>15</ymax></bndbox><truncated>1</truncated></object>")
        good = "1 .5 .1 .8 .1\n"
        result, = prep.rectangles(good, "<a>" + node + "</a>", 100, 100)
        self.assertTrue(result[2])
        for text, xml in ((good, node * 2), (good * 2, node * 2), ("1 .5 .2 .8 .1", node)):
            with self.assertRaises(ValueError):
                list(prep.rectangles(text, "<a>" + xml + "</a>", 100, 100))

    def test_image_checks(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("pixel reconstruction requires OpenCV and NumPy")
        a = np.arange(100, dtype=np.uint8).reshape(10, 10)
        raw, seen, gray = cv2.imencode(".png", a)[1].tobytes(), set(), set()
        prep.unique_pixels(raw, seen, gray)
        with self.assertRaises(ValueError):
            prep.unique_pixels(cv2.imencode(".bmp", a)[1].tobytes(), seen, gray, add=False)
        with self.assertRaises(ValueError):
            prep.unique_pixels(raw, seen, set())


class LockTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        inputs = self.folder / "inputs"
        inputs.mkdir()
        self.refs, self.manifest = [], []
        for i, label in enumerate(["‘ক্ষ’ ।", "ঝিলিক"]):
            raw = f"mock input {i}".encode()
            key = prep.digest(raw)
            (inputs / (key + ".jpg")).write_bytes(raw)
            self.manifest.append(dict(id=key, img=key + ".jpg", image_sha256=key))
            self.refs.append(dict(id=key, ref=label, folder="AB"[i], strict=i == 0,
                                  xml_truncated=False, ordinal_gap=i == 1))
        blind = b"".join(prep.pack(r) + b"\n" for r in self.manifest)
        (inputs / "manifest.jsonl").write_bytes(blind)
        labels = prep.pack(self.refs)
        (self.folder / "refs.json").write_bytes(labels)
        self.enterContext(patch.object(prep, "LABELS", prep.digest(labels)))
        self.enterContext(patch.object(prep, "MANIFEST", prep.digest(blind)))
        self.gpu = "11111111-1111-4444-aaaa-111111111111"
        self.evidence = []
        for tag in study.ADAPTERS:
            checksum = prep.digest(tag.encode())
            report = study.training_recipe(tag, checksum)
            report.update(metrics=[dict(epoch=i, train_nll=1., dev_nll=dict(bn=1., bps=2., paper=3.),
                                        targets=300, paper_targets=256 if tag.startswith("fields") else 512)
                                   for i in (1, 2)])
            if tag.startswith("vision"):
                report["vision_tail"] = True
            if tag == "fields11-base-full":
                report.update(input_pipeline={"mode": "serial"}, input_timing={})
            path = self.folder / (tag + ".json")
            path.write_bytes(prep.pack(report))
            self.evidence.append((tag, path, checksum))

    def lock(self):
        self.checksum = study.lock_study(self.folder, "GPU-" + self.gpu, self.evidence)
        self.pins = json.loads((self.folder / "lock.json").read_bytes())

    def test_incomplete_duplicate_or_wrong_checkpoint(self):
        for bad in [self.evidence[:-1], self.evidence + self.evidence[:1]]:
            with self.assertRaises(ValueError):
                study.lock_study(self.folder, self.gpu, bad)
        tag, path, stamp = self.evidence[-1]
        report = json.loads(path.read_bytes())
        for change in [dict(vision_tail=False), dict(metrics=[]), dict(steps=100), dict(sources=[]),
                       dict(adapter_sha256="a" * 64), dict(base_revision="incorrect")]:
            with self.assertRaises(ValueError):
                study.check_training(tag, dict(report, **change), stamp)
        self.assertFalse((self.folder / "lock.json").exists())

    def test_inputs_and_lock_immutable(self):
        self.lock()
        with self.assertRaises(FileExistsError):
            self.lock()
        with self.assertRaises(ValueError):
            study.score(self.folder, self.folder, "f" * 64)
        stray = self.folder / "inputs/refs.json"
        stray.write_bytes(b"[]")
        with self.assertRaises(ValueError):
            study.inputs(self.folder)
        stray.unlink()
        (self.folder / "inputs" / self.manifest[0]["img"]).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            study.inputs(self.folder)

    def mock_runs(self):
        self.lock()
        for i, (tag, parent) in enumerate(study.PARENTS.items(), 1):
            folder = self.folder / tag
            folder.mkdir()
            snapshot = study.bench.MODELS[parent]
            predictions = [
                dict(item, engine=snapshot.repo, revision=snapshot.revision, hyp=s, raw_hyp=s,
                     prompt_tokens=8, tokens=n, truncated=n == 256)
                for item, s, n in zip(self.manifest, ["ক্ষ।", ""], [3, 256], strict=True)]
            batch = dict(n=2, tokens=259, padded_input_width=8, seconds=.5, generate_seconds=.25)
            stamp = datetime.fromisoformat(self.pins["created"]) + timedelta(seconds=i)
            summary = dict(study.RUNTIME, timestamp=stamp.isoformat(), gpu_uuid=self.gpu,
                           repo=snapshot.repo, revision=snapshot.revision, seed=42, prompt="OCR:",
                           batch_size=8, script_sha256=study.UNTRIMMED, decode=study.bench.DECODE,
                           dtype="torch.bfloat16", text_attention="sdpa", vision_attention="sdpa",
                           mrope_section=[16, 24, 24], warmup=batch, empty=1, truncated=1,
                           peak_reserved_mib=200., peak_allocated_mib=100., load_seconds=.1,
                           input_sha256=prep.digest(json.dumps(self.manifest, sort_keys=True).encode()),
                           **study.bench.summarize([batch]))
            if tag in study.ADAPTERS:
                summary["adapter_sha256"] = self.pins["adapters"][tag]["adapter_sha256"]
            (folder / "summary.json").write_bytes(prep.pack(summary))
            (folder / "batches.jsonl").write_bytes(prep.pack(batch))
            (folder / "predictions.jsonl").write_bytes(b"\n".join(map(prep.pack, predictions)))

    def test_complete_paired_score_and_held_order(self):
        self.mock_runs()
        result = study.score(self.folder, self.folder, self.checksum)
        self.assertEqual(list(result["runs"]), list(study.PARENTS))
        groups = result["runs"]["base"]["metrics"]
        self.assertEqual(groups["strict/A"]["conj_ok"], 1)
        self.assertEqual(groups["all/A"]["exact"], 1)
        self.assertEqual(groups["all/B"]["empty"], 1)
        self.assertEqual(groups["all/B"]["GER_%"], 100)
        self.assertEqual(groups["all/pooled"]["caps"], 1)
        self.assertEqual(groups["strict/pooled"]["ordinal_gap"], 0)

    def test_swapped_arm_hardware_order_or_cache(self):
        self.mock_runs()
        first = self.folder / "paired10-base-full" / "summary.json"
        original = json.loads(first.read_bytes())
        for change in [dict(adapter_sha256="f" * 64), dict(gpu_uuid="other"), dict(batch_size=4),
                       dict(timestamp=self.pins["created"]), dict(decode_experiment={}),
                       dict(seed=43), dict(torch="other"), dict(prompt="different")]:
            first.write_bytes(prep.pack(dict(original, **change)))
            with self.subTest(change=change), self.assertRaises(ValueError):
                study.score(self.folder, self.folder, self.checksum)


if __name__ == "__main__":
    unittest.main()
