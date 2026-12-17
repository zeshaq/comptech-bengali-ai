"""CPU-only checks for the frozen, anonymized BanglaLekha probe."""
from collections import Counter
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import banglalekha as bl


class NumeralTests(unittest.TestCase):
    def test_balanced_forms_and_distinct_composites(self):
        labels = bl.targets()
        self.assertEqual(labels, bl.targets())
        self.assertEqual(Counter(map(len, labels)), {1: 400, 4: 400})
        self.assertEqual(len(set(labels[400:])), 400)
        self.assertTrue(all(len(set(label)) == 4 for label in labels[400:]))
        for group in (labels[:400], labels[400:]):
            for column in zip(*group, strict=True):
                self.assertEqual(Counter(column), {d: 40 for d in bl.DIGITS})

    def test_render_map_and_strip_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            group = {}
            for cls, value in [(51, 200), (52, 170), (59, 90), (60, 30)]:
                src = Path(tmp) / f"private_{cls}.png"
                Image.new("L", (10, 10), value).save(src)
                group[cls] = (bl.digest(src.read_bytes()), None, src)
            png = bl.render(group, "০১৮৯")
            with Image.open(io.BytesIO(png)) as out:
                self.assertEqual(out.size, (312, 96))
                self.assertEqual(out.info, {})
                self.assertEqual(out.getpixel((0, 0)), 255)
                self.assertEqual([out.getpixel((x, 48)) for x in (48, 120, 192, 264)], [55, 85, 165, 225])
            src.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                bl.render(group, "৯")

    def test_mismatched_source_label_and_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "51"
            source.mkdir()
            (source / "123_60.png").touch()
            with self.assertRaisesRegex(ValueError, "class mismatch"):
                bl.inventory(root)
            with self.assertRaisesRegex(ValueError, "invalid class"):
                bl.inventory(root / "missing")

    def test_anonymous_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ready"
            expected = []
            for i, data in enumerate((b"abc", b"def")):
                key = bl.digest(data).hex()
                expected.append(dict(id=f"n{i:04d}", img=key + ".png", image_sha256=key))
            payload = "".join(json.dumps(r) + "\n" for r in expected).encode()
            with patch.object(bl, "inventory", return_value=[{}, {}]), patch.object(bl, "targets", return_value=["০", "১"]), \
                    patch.object(bl, "render", side_effect=[b"abc", b"def"]), patch.object(bl, "MANIFEST", bl.digest(payload).hex()), \
                    patch("builtins.print"):
                bl.prepare(None, out)
            self.assertEqual(bl.bench.load_records(out), expected)
            self.assertEqual({f.name for f in out.iterdir()}, {"manifest.jsonl", *(r["img"] for r in expected)})
            with self.assertRaisesRegex(ValueError, "unexpected numeral probe"):
                bl.compare(out, {})

    def test_script_and_leading_zero_metrics(self):
        def metric(raw, truncated=False):
            return bl.measure("০৪২১", dict(raw_hyp=raw, hyp=raw.strip(), truncated=truncated))

        self.assertEqual(metric("০৪২১")["raw_exact"], 1)
        self.assertEqual(metric(" ০৪২১\n")["exact"], 1)
        self.assertEqual(metric(" ০৪২১\n")["raw_exact"], 0)
        mixed = metric("০421")
        self.assertEqual((mixed["exact"], mixed["equivalent"], mixed["zero_equivalent"]), (0, 1, 1))
        self.assertEqual(metric("421")["wrong_digits"], 1)
        self.assertEqual(metric("0421.")["malformed"], 1)
        self.assertEqual(metric("০ ৪২১")["equivalent"], 0)
        self.assertEqual(metric("٠٤٢١")["equivalent"], 0)
        self.assertEqual(metric("০৪২১", True)["truncated"], 1)
        self.assertEqual(metric("")["empty"], 1)
        self.assertEqual(metric("")["edits"], 4)

    def test_model_roles_are_pinned(self):
        model = bl.bench.MODELS["v1"]
        summary = dict(repo=model.repo, revision=model.revision, batch_size=8, torch="2.8.0+cu128", cuda="12.8",
                       transformers="5.14.1", mrope_section=[16, 24, 24], vision_attention="sdpa",
                       text_attention="sdpa", gpu="NVIDIA L40S", gpu_uuid="device")
        bl.check_model("v1", summary)
        for tag in ("specialist", "mixed"):
            bl.check_model(tag, dict(summary, adapter_sha256=bl.MODELS[tag][1]))
            with self.assertRaises(ValueError):
                bl.check_model(tag, summary)
        for change in (dict(adapter_sha256=bl.MODELS["mixed"][1]), dict(batch_size=16), dict(torch="wrong"),
                       dict(revision="wrong"), dict(text_attention="eager")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                bl.check_model("v1", dict(summary, **change))

    def test_paired_deltas(self):
        yes = dict(exact=1)
        no = dict(exact=0)
        self.assertEqual(bl.paired([no, no], [yes, yes], "exact"),
                         dict(gains=2, losses=0, delta_pp=100.0, interval95_pp=[100., 100.]))
        with self.assertRaises(ValueError):
            bl.paired([no, no], [yes], "exact")


if __name__ == "__main__":
    unittest.main()
