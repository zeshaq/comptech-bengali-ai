"""CPU checks for ordered layout scoring and blind staging."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import UUID

import numpy as np

from eval import spotting_layout as s
from score_ocr_lines import UNTRIMMED


def box(x, y=0, width=10):
    return [(x, y), (x + width, y), (x + width, y + 10), (x, y + 10)]


def answer(text, cap=False):
    return dict(hyp=text.strip(), raw_hyp=text, truncated=cap)


def receipt(path, model, records, texts):
    parent = s.bench.MODELS[model]
    rows = [dict(record, **answer(text), tokens=2, prompt_tokens=20,
                 engine=parent.repo, revision=parent.revision)
            for record, text in zip(records, texts, strict=True)]
    batch = dict(n=1, tokens=2, padded_input_width=20, seconds=1.0, generate_seconds=.9)
    batches = [batch] * len(records)
    summary = dict(s.bench.summarize(batches), script_sha256=UNTRIMMED, warmup=batch,
                   repo=parent.repo, revision=parent.revision, seed=42, batch_size=1,
                   decode=s.bench.DECODE, prompt="OCR:", dtype="torch.bfloat16",
                   gpu="NVIDIA L40S", gpu_uuid=str(UUID(int=1)), torch="2.8.0+cu128",
                   cuda="12.8", transformers="5.14.1", mrope_section=[16, 24, 24],
                   text_attention="sdpa", vision_attention="sdpa", truncated=0,
                   input_sha256=sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
                   empty=sum(not row["hyp"] for row in rows))
    path.mkdir()
    for name, items in (("predictions", rows), ("batches", batches)):
        (path / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in items))
    (path / "summary.json").write_text(json.dumps(summary))
    return summary


class LayoutTests(unittest.TestCase):
    def test_merged_row_can_be_perfect_text(self):
        page = dict(kind="grid", lines=[dict(ref="সাত", quad=box(x, y))
                                       for y in (0, 20) for x in (0, 20)])
        lines = [dict(id="a", poly=box(0, width=30)), dict(id="b", poly=box(0, 20), cell=[1, 0]),
                 dict(id="c", poly=box(20, 20), cell=[1, 1])]
        counts = s.measure(page, lines, dict(a=answer("সাত সাত"), b=answer("সাত"), c=answer("সাত")))
        self.assertEqual((counts["g_err"], counts["exact"], counts["exact_pages"]), (0, 2, 0))
        self.assertEqual((counts["center_distinct"], counts["center_single"]), (4, 2))
        self.assertEqual((counts["center_merged_rows"], counts["center_tagged"]), (1, 2))
        self.assertEqual((counts["references"], counts["misses"], counts["extras"]), (4, 2, 1))

    def test_matches_spotting_metrics_including_omissions_caps_order_and_script(self):
        refs = [dict(quad=box(x), ref=t, hyp=t, truncated=False)
                for x, t in [(0, "২"), (20, "৭।")]]
        lines = [dict(id=i, poly=box(x), box_r=[0, 0, 10, 10]) for i, x in enumerate((20, 0, 0))]
        rows = {0: answer(" ৭৷ "), 1: answer("২", True), 2: answer("2")}
        for length in (0, 2, 3):
            selected = lines[:length]
            counts = s.measure(dict(kind="plain", lines=refs), selected, rows)
            native = [dict(quad=line["poly"], text="", **rows[line["id"]]) for line in selected]
            expected = s.spotting.measure(dict(lines=refs, detected=native, error=None,
                                               raw_nonempty=bool(native), nonempty=bool(native)))
            for name in ("references", "matches", "misses", "extras", "duplicates", "inversions", "g_ref"):
                self.assertEqual(counts[name], expected[name])
            for name in ("exact", "caps", "g_err"):
                self.assertEqual(counts[name], expected["reread_" + name])
        self.assertEqual((counts["duplicates"], counts["inversions"], counts["exact"]), (1, 1, 1))
        rows[1] = answer("2")
        self.assertEqual(s.measure(dict(kind="plain", lines=refs), lines, rows)["exact"], 1)

    def test_blank_responses_separate(self):
        page = dict(kind="blank", lines=[])
        for text in (" ", "২"):
            counts = s.measure(page, [dict(id=1, poly=box(0))], {1: answer(text)})
            self.assertEqual((counts["blank_detected"], counts["blank_raw_nonempty"]), (1, 1))
            self.assertEqual(counts["blank_nonempty"], int(bool(text.strip())))
            self.assertNotIn("g_err", counts)
        self.assertEqual(s.measure(page, [], {})["blank_detected"], 0)

    def test_stage_and_scoring_receipts(self):
        page = dict(kind="plain", id="source", lines=[dict(ref="private", quad=box(0))])
        source = [(page, np.zeros((10, 10, 3), np.uint8))]
        polygon = box(0)

        def detect(image):
            return dict(angle=1, lines=[dict(box_r=[0, 0, 10, 10], poly=polygon)])

        def cut(image, result):
            return [255 - image]

        methods = dict.fromkeys(("v3", "v5"), (detect, cut))
        with TemporaryDirectory() as tmp, patch.object(s, "METHODS", methods):
            trials, records, files = s.reconstruct(source)
            self.assertEqual((trials, records, files), s.reconstruct(source))
            self.assertNotEqual(records[0]["id"], records[1]["id"])
            self.assertEqual(records[0]["image_sha256"], records[1]["image_sha256"])
            self.assertNotIn(b"private", files["manifest.jsonl"])
            root = Path(tmp) / "stage"
            with patch.object(s, "CROPS", sha256(files["manifest.jsonl"]).hexdigest()):
                s.stage(root, files, True)
                s.stage(root, files, False)
                self.assertEqual(s.bench.load_records(root / "inputs"), records)
                self.assertEqual(s.cv2.imread(str(root / "inputs" / records[0]["img"])).min(), 255)
                with self.assertRaises(FileExistsError):
                    s.stage(root, files, True)
                for name in ("manifest.jsonl", records[0]["img"]):
                    path = root / "inputs" / name
                    path.write_bytes(b"changed")
                    with self.assertRaises(ValueError):
                        s.stage(root, files, False)
                    path.write_bytes(files[name])
                polygon = box(1)
                _, changed, altered = s.reconstruct(source)
                self.assertEqual(records[0]["image_sha256"], changed[0]["image_sha256"])
                with self.assertRaisesRegex(ValueError, "detector"):
                    s.stage(root, altered, False)
                with self.assertRaisesRegex(ValueError, "fixture"):
                    (root / "refs.json").write_text("[]")
                    list(s.pages(root))
            base, v1 = Path(tmp) / "base", Path(tmp) / "v1"
            receipt(base, "base", records, ["private", "private"])
            info = receipt(v1, "v1", records, ["private", ""])
            result = s.score(trials, records, (base, v1))
            self.assertEqual(result["base"]["metrics"]["v3"]["all"]["ger_percent"], 0)
            self.assertEqual(result["v1"]["metrics"]["v5"]["all"]["ger_percent"], 100)
            self.assertEqual(result["base"]["usage"]["v5"], dict(calls=1, prompt=20, generated=2, seconds=1.0))
            self.assertEqual(result["v1"]["repeat_differences"], 1)
            self.assertNotIn("private", json.dumps(result))
            with self.assertRaises(ValueError):
                s.score(trials, records, (v1, base))
            for edit in (dict(gpu_uuid=str(UUID(int=2))), dict(batch_size=2), dict(adapter_sha256="x"),
                         dict(decode_experiment={}), dict(vision_offsets={}),
                         dict(transformers="other"), dict(input_sha256="other"), dict(prompt="Spotting:")):
                (v1 / "summary.json").write_text(json.dumps(info | edit))
                with self.assertRaises(ValueError):
                    s.score(trials, records, (base, v1))


if __name__ == "__main__":
    unittest.main()
