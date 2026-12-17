"""Tests for the frozen paired boundary classifier comparison."""
from io import BytesIO
from pathlib import Path
import tempfile
import unittest

from PIL import Image

import cut_trial as trial


class TrialTest(unittest.TestCase):
    def test_text_change_counts_only_identical_rectangles(self):
        a, b, c = (0, 2, 6, 8), (9, 2, 16, 8), (20, 2, 26, 8)
        refs = [dict(words=[dict(box=list(a), text="০৪"), dict(box=list(b), text="ABC")])]
        before = [{a: "04", b: "ABC", c: "X", (30, 1, 32, 8): "২"}]
        after = [{a: "০৪", b: "AB", c: "Y", (31, 1, 32, 8): "3"}]
        self.assertEqual(trial.shared(refs, before, after),
                         dict(shared=3, changed=3, digit_changes=1, exact_gained=1, exact_lost=1))
        self.assertEqual(trial.shared(refs, before, before)["changed"], 0)
        with self.assertRaises(ValueError):
            trial.shared(refs, before, after * 2)

    def test_geometry_excludes_logits_and_readings(self):
        row = dict(id="same", contrast=60, extent=[0, 2, 18, 9], gaps=[[6, 9, .5]], words=[])
        key = trial.mask_signature(row)
        self.assertEqual(key, trial.mask_signature(dict(row, gaps=[[6, 9, -1]], words=[{}])))
        for changes in (dict(contrast=59), dict(extent=[]), dict(gaps=[[6, 10, .5]]), dict(id="other")):
            self.assertNotEqual(key, trial.mask_signature(dict(row, **changes)))

    def test_unreviewed_runtime_or_head(self):
        info = dict(tag="printed-cuts-1", parent=trial.trial.collector.CHECKPOINT, reader=trial.READER,
                    head="replay", proof=trial.HEADS["replay"], mask="robust", scripts=trial.SCRIPTS,
                    input_sha256="sha", n=33, batch=32, seed=1217, score_kind="ctc", cut_threshold=0,
                    gap_batch=1024, word_batch=192, torch="2.8.0+cu128", cuda="12.8", gpu_name="NVIDIA L40S",
                    cudnn_benchmark=False, cudnn_tf32=True, matmul_tf32=False, gpu="one",
                    batch_seconds=[2., 1.], batch_p50=1, batch_p95=2, setup_seconds=2, seconds=3, lines_s=11,
                    peak_allocated_mib=1, peak_reserved_mib=2)
        args = "robust-replay", dict(images=33, inputs_sha256="sha"), trial.digest(b"one")
        trial.check_report(info, *args)
        for change in (dict(proof=trial.HEADS["narrow"]), dict(reader="bad"), dict(mask="mask"),
                       dict(gpu="two"), dict(matmul_tf32=0), dict(setup_seconds=True),
                       dict(cut_threshold=False), dict(batch_p50=1.5), dict(peak_allocated_mib=3),
                       dict(seconds=2), dict(lines_s=1), dict(batch_seconds=[1., 0., 2.])):
            with self.assertRaises(ValueError):
                trial.check_report(dict(info, **change), *args)

    def test_recompute_observations_and_projection(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            buf = BytesIO()
            image = Image.new("L", (18, 10), 230)
            image.paste(20, (2, 2, 7, 8))
            image.save(buf, format="PNG")
            key = trial.digest(buf.getvalue())
            item = dict(id=key, image_sha256=key, img=key + ".png", width=18, height=10)
            (p / item["img"]).write_bytes(buf.getvalue())
            box = [2, 2, 7, 8]
            words = [dict(text="৪", box=box, score=.3)]
            row = dict(item, extent=box, contrast=210, gaps=[], words=words)
            batch = trial.pack(row)
            (p / "observations.jsonl").write_bytes(batch)
            record = dict(observations_sha256=trial.digest(batch), n=1, gaps=0, regions=1,
                          predictions_sha256=trial.digest(trial.pack(dict(item, words=words))),
                          seconds=.05, lines_s=20, batch_p50=.05, batch_p95=.05,
                          peak_allocated_mib=10, peak_reserved_mib=12)
            proof = trial.pack(record)
            (p / "summary.json").write_bytes(proof)
            pin = trial.digest(proof)
            for mode in ("robust-narrow", "mask-replay"):
                out, _ = trial.observations(p, p, [item], mode, pin)
                self.assertEqual(out, [row])
                with self.assertRaises(ValueError):
                    trial.observations(p, p, [dict(item, width=21)], mode, pin)
            with self.assertRaises(ValueError):
                trial.observations(p, p, [item], "mask-parent", "0"*64)
            bad = trial.pack(dict(record, predictions_sha256="0"*64))
            (p / "summary.json").write_bytes(bad)
            with self.assertRaisesRegex(ValueError, "projection"):
                trial.observations(p, p, [item], "mask-replay", trial.digest(bad))
            (p / "observations.jsonl").write_bytes(batch + batch)
            with self.assertRaisesRegex(ValueError, "Changed observations"):
                trial.observations(p, p, [item], "mask-replay", trial.digest(bad))
