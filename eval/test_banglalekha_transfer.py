"""CPU-only fixtures, independent of the dataset, checkpoints and hardware."""
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

import banglalekha_transfer as t


def row(text, cap=False):
    return dict(hyp=text.strip(), raw_hyp=text, truncated=cap)


class Probe(unittest.TestCase):
    def test_new_balanced_targets(self):
        singles, lines = t.targets()[:250], t.targets()[250:]
        self.assertEqual(len(set(lines)), 250)
        self.assertFalse(set(lines) & set(t.bl.targets()[400:]))
        self.assertTrue(all(len(s) == len(set(s)) == 4 for s in lines))
        for position in (singles, *zip(*lines, strict=True)):
            self.assertEqual(Counter(position), dict.fromkeys(t.bl.DIGITS, 25))

    def test_layout_and_pairing(self):
        order = t.layout()
        self.assertEqual(len(order), 1500)
        self.assertEqual(set(order), {(i, m) for i in range(500) for m in t.MODES})
        for j in range(0, 1488, 8):
            block = order[j:j + 8]
            self.assertEqual(len({m for _, m in block}), 1)
            self.assertEqual([i for i, _ in block], list(range(block[0][0], block[0][0] + 8)))
            self.assertEqual(block[0][0] % 8, 0)
        self.assertEqual(set(m for _, m in order[-4:]), set(t.MODES))
        refs = t.targets()
        labels = [(i, m, refs[i], str(k)) for k, (i, m) in enumerate(order)]
        rows = [dict(row(ref if i % 2 else ""), id=k) for i, _, ref, k in labels]
        grouped = t.group(labels, rows)
        for length in (1, 4):
            for mode in t.MODES:
                self.assertEqual([r["exact"] for r in grouped[length][mode]], [0, 1] * 125)
        for invalid in (rows[::-1], rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                t.group(labels, invalid)
        with self.assertRaises(ValueError):
            t.group(labels[:1] * 2, rows[:1] * 2)
        with self.assertRaises(ValueError):
            t.bind(rows)

    def test_box_centers_and_contrast(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "artificial.png"
            Image.new("L", (20, 10), 255).save(path)
            group = dict.fromkeys(range(51, 61), (t.bl.digest(path.read_bytes()), None, path))
            for ref in ("০", "১২৩৪"):
                variants = t.variants(group, ref)
                self.assertEqual(variants["normal"], t.bl.render(group, ref))
                for mode, ink, size in (("normal", 0, 64), ("faint", 207, 64), ("small", 0, 32)):
                    with Image.open(BytesIO(variants[mode])) as image:
                        self.assertEqual(image.size, (24 + 72 * len(ref), 96))
                        self.assertEqual(image.getextrema(), (ink, 255))
                        for i in range(len(ref)):
                            center = 48 + i * 72
                            self.assertEqual(image.getpixel((center - size // 2, 48)), ink)
                            self.assertEqual(image.getpixel((center + size // 2, 48)), 255)
                            self.assertEqual(image.getpixel((center, 48 + size // 4)), 255)
            path.write_bytes(b"replaced")
            with self.assertRaises(ValueError):
                t.variants(group, "০")
            (Path(folder) / "manifest.jsonl").write_text("{}\n")
            with self.assertRaises(ValueError):
                t.inputs(Path(folder))


class Metrics(unittest.TestCase):
    def test_strict_sequence_and_leading_zero(self):
        ref = "০১২৩"
        for text, category in ((" ০১২৩ ", "exact"), ("0১2৩", "script_only"), ("০১২", "wrong_digits"),
                               ("১২৩", "wrong_digits"), ("১২৩.", "malformed"), ("", "empty")):
            m = t.measure(ref, row(text))
            self.assertEqual(m[category], 1)
            self.assertEqual(sum(m[k] for k in ("exact", "script_only", "wrong_digits", "malformed", "empty")), 1)
            self.assertEqual(m["raw_exact"], 0)
            self.assertEqual(m["value_error"], 1 - m["equivalent"])
            self.assertEqual(m["zero_dropped"], int(text == "১২৩"))
        self.assertEqual(t.measure(ref, row("123"))["zero_dropped"], 1)
        self.assertEqual(t.measure("০", row(""))["leading_zero"], 0)
        self.assertEqual(t.measure("০", row(""))["zero_dropped"], 0)

    def test_paired_losses_include_nonempty_answers(self):
        ref = "০১২৩"
        correct = t.measure(ref, row(ref))
        normal = [correct] * 4 + [t.measure(ref, row(""))]
        faint = [t.measure(ref, row(text, cap=text == "?")) for text in ("", "123", "?", "0123", ref)]
        paired = t.summary({4: dict(normal=normal, faint=faint)})[4]["faint"]["vs_normal"]
        self.assertEqual(paired["exact"]["losses"], 4)
        self.assertEqual(paired["exact"]["gains"], 1)
        self.assertEqual(paired["exact"]["delta_pp"], -60)
        self.assertEqual(paired["equivalent"]["losses"], 3)
        self.assertEqual(paired["zero_dropped"], dict(appeared=1, resolved=0))
        self.assertEqual(paired["empty"], dict(appeared=1, resolved=1))
        for key in ("empty", "wrong_digits", "malformed", "script_only", "truncated"):
            self.assertEqual(paired["normal_exact_to_" + key], 1)


class Checkpoints(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pins = {tag: str(i) * 64 for i, tag in enumerate(t.ADAPTED)}
        self.evidence = {}
        for tag, checksum in self.pins.items():
            model = t.bench.MODELS[tag.split("-")[0]]
            fields = tag.endswith("-fields")
            sources = [["bps", "train", t.BPS, "dev", t.BPS_DEV],
                       ["bn", "rehearsal/train", t.BN, "rehearsal/val", t.BN_DEV],
                       ["paper", "paper/train", t.FIELDS if fields else t.PAPER, "paper/dev", t.PAPER_DEV]]
            metrics = [dict(epoch=i, train_nll=1, dev_nll=dict(bps=1, bn=2, paper=3), targets=100000,
                            paper_targets=256 if fields else 512) for i in (1, 2)]
            report = dict(t.RUNTIME, repository=model.repo, base_revision=model.revision, seed=1217,
                          batch=8, epochs=2, rank=16, lr=0.0002, examples=15492, steps=3874,
                          trainable=2506752, scripts=t.training_scripts(fields),
                          adapter_sha256=checksum, sources=sources, metrics=metrics)
            path = self.root / tag
            path.write_text(json.dumps(report))
            self.evidence[tag] = (path, checksum)

    def test_preflight_and_lock(self):
        self.assertEqual(t.proposed_pins(self.evidence), self.pins)
        path = self.root / "pins.json"
        with patch.object(t, "PINS", path):
            for invalid in ({}, dict.fromkeys(t.ADAPTED), dict.fromkeys(t.ADAPTED, "a" * 64),
                            {**self.pins, "v1-full": "f" * 64}):
                path.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    t.proposed_pins(self.evidence, require_lock=True)
            path.write_text(json.dumps(self.pins))
            self.assertEqual(t.proposed_pins(self.evidence, require_lock=True), self.pins)
            with self.assertRaises(ValueError):
                t.compare(self.root, {})

    def test_reject_wrong_parent_role_schedule_or_digest(self):
        tag = "base-fields"
        path, checksum = self.evidence[tag]
        original = json.loads(path.read_text())
        for wrong in (dict(steps=3873), dict(base_revision=t.bench.MODELS["v1"].revision),
                      dict(sources=[]), dict(metrics=[]), dict(adapter_sha256="f" * 64),
                      dict(vision_tail=True), dict(trainable=3096576), dict(scripts=t.training_scripts(False))):
            path.write_text(json.dumps(dict(original, **wrong)))
            with self.assertRaises(ValueError):
                t.proposed_pins(self.evidence)
        with self.assertRaises(ValueError):
            t.check_training("base-full", original, checksum)
        original["metrics"][0]["paper_targets"] = 512
        with self.assertRaises(ValueError):
            t.check_training(tag, original, checksum)

    def test_reject_wrong_inference_adapter_or_batch(self):
        model = t.bench.MODELS["base"]
        meta = dict(t.RUNTIME, repo=model.repo, revision=model.revision, batch_size=8, gpu_uuid="example",
                    text_attention="sdpa", vision_attention="sdpa", mrope_section=[16, 24, 24])
        t.check_arm("base", meta, self.pins)
        adapted = dict(meta, adapter_sha256=self.pins["base-fields"])
        t.check_arm("base-fields", adapted, self.pins)
        for tag, wrong in (("base", adapted), ("base-full", adapted), ("base-fields", meta),
                           ("v1", meta), ("base", dict(meta, batch_size=1)), ("base", dict(meta, gpu_uuid=""))):
            with self.assertRaises(ValueError):
                t.check_arm(tag, wrong, self.pins)


if __name__ == "__main__":
    unittest.main()
