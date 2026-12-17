import copy
from io import BytesIO
from pathlib import Path
import tempfile
import unittest

from PIL import Image

import boundary_trial as trial


def fixture():
    gold = [dict(box=[2, 2, 6, 8], text="২"), dict(box=[10, 2, 16, 8], text="B")]
    ref = dict(group="line", blank=False, words=gold, tone="strong", spacing="regular", texture="plain",
               paper="plain")
    obs = dict(words=[dict(w, score=.5) for w in gold], extent=[2, 2, 16, 8], gaps=[[6, 10, .25]])
    return ref, obs


class BoundaryTest(unittest.TestCase):
    def test_boundaries_without_double_credit(self):
        ref, _ = fixture()
        gold = ref["words"] + [dict(text="C", box=[22, 2, 29, 8])]
        self.assertEqual(trial.cuts(gold, [[6, 10, -.01], [16, 22, 0.]]),
                         dict(spaces=2, possible=2, cuts=1, correct_cuts=1, extra_cuts=0))
        self.assertEqual(trial.cuts(gold, [[6, 22, 1]])["correct_cuts"], 1)
        self.assertEqual(trial.cuts(gold, [[5, 8, 1]])["correct_cuts"], 0)
        self.assertEqual(trial.cuts(gold, [[8, 10, 1]])["correct_cuts"], 1)
        self.assertEqual(trial.cuts([], [[4, 10, 1]])["extra_cuts"], 1)

    def test_letter_and_script_errors(self):
        ref, obs = fixture()
        obs["words"][0]["text"] = "2"
        counts, hits = trial.line(ref, obs)
        self.assertEqual(hits, [False, True])
        self.assertEqual(counts["digit_script_only"], 1)
        self.assertEqual(counts["digit_exact"], 0)
        self.assertEqual(counts["line_joint"], 0)
        self.assertEqual(counts["bengali_ref"], 1)
        self.assertEqual(counts["latin_correct"], 1)

    def test_empty_blank_and_false_read(self):
        ref, obs = fixture()
        blank = dict(ref, tone="none", spacing="none", words=[], blank=True)
        empty = dict(words=[], extent=[], gaps=[])
        result, _ = trial.summarize([ref, blank, blank], [empty, empty, obs])
        self.assertEqual(result["all"]["no_mask"], 1)
        self.assertEqual(result["all"]["blank_correct"], 1)
        self.assertEqual(result["all"]["blank_digits"], 1)
        self.assertEqual(result["all"]["extra"], 2)
        self.assertEqual(result["all"]["missed"], 2)
        self.assertEqual(result["all"]["joint_recall"], 0)
        self.assertEqual(result["blank/plain"]["abstention"], .5)
        self.assertIsNone(result["blank/plain"]["joint_recall"])

    def test_paired_changes_and_resampling_unit(self):
        ref, good = fixture()
        bad = copy.deepcopy(good)
        bad["words"][0]["text"] = "৯"
        refs = [ref, ref] * 10
        _, before = trial.summarize(refs, [bad] * len(refs))
        _, after = trial.summarize(refs, [good, bad] * 10)
        out = trial.paired(refs, before, after)
        self.assertEqual(out["groups"], 1)
        self.assertEqual(out["paired_95"], dict(word_delta_pp=[25., 25.], line_delta_pp=[50., 50.]))
        self.assertEqual(out["scopes"]["all"]["word_gained"], 10)
        self.assertEqual(out["scopes"]["multi/strong/regular/plain"]["line_lost"], 0)
        self.assertEqual(trial.paired(refs, after, before)["scopes"]["all"]["line_lost"], 10)

    def test_corrupt_or_swapped_projection(self):
        ref, obs = fixture()
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            image = Image.new("L", (18, 10), 232)
            for word in ref["words"]:
                image.paste(30, word["box"])
            buf = BytesIO()
            image.save(buf, format="PNG")
            key = trial.digest(buf.getvalue())
            item = dict(id=key, image_sha256=key, img=key + ".png", width=18, height=10)
            (p / item["img"]).write_bytes(buf.getvalue())
            batch = trial.pack(dict(item, **obs, contrast=202))
            (p / "observations.jsonl").write_bytes(batch)
            record = dict(observations_sha256=trial.digest(batch), n=1, gaps=1, regions=2,
                          predictions_sha256=trial.digest(trial.pack(dict(item, words=obs["words"]))),
                          seconds=.05, lines_s=20, batch_p50=.05, batch_p95=.05,
                          peak_allocated_mib=10, peak_reserved_mib=12)
            proof = trial.pack(record)
            (p / "summary.json").write_bytes(proof)
            pin = trial.digest(proof)
            rows, _ = trial.verified_run(p, p, [item], "original", pin, {})
            self.assertEqual(rows[0]["words"], obs["words"])
            with self.assertRaisesRegex(ValueError, "summary"):
                trial.verified_run(p, p, [item], "original", "0"*64, {})
            with self.assertRaises(ValueError):
                trial.verified_run(p, p, [dict(item, width=19)], "original", pin, {})
            bad = trial.pack(dict(record, predictions_sha256="a"*64))
            (p / "summary.json").write_bytes(bad)
            with self.assertRaisesRegex(ValueError, "projection"):
                trial.verified_run(p, p, [item], "original", trial.digest(bad), {})
            (p / "observations.jsonl").write_bytes(batch + batch)
            with self.assertRaisesRegex(ValueError, "Changed observations"):
                trial.verified_run(p, p, [item], "original", trial.digest(bad), {})

    def test_summary_rejects_flag_or_batch_time_drift(self):
        settings = dict(seed=1217, cut_threshold=0, gap_batch=1024, word_batch=192, cudnn_benchmark=False,
                        matmul_tf32=False, cudnn_tf32=True, adaptive_mask=True, adaptive_gap=False)
        info = dict(tag="syllable-27-adaptive", mode="mask", model_sha256=trial.collector.CHECKPOINT,
                    config_sha256=trial.collector.CONFIG, training_sha256=trial.collector.TRAINING,
                    scripts=trial.PINS, script_sha256=trial.PINS["observe_adaptive.py"], score_kind="ctc",
                    settings=settings, gpu="one", gpu_name="NVIDIA L40S", torch="2.8.0+cu128", cuda="12.8",
                    batch=32, n=33, input_sha256="test", batch_seconds=[1, 2], batch_p50=1, batch_p95=2,
                    load_seconds=2, seconds=3, lines_s=11, peak_allocated_mib=1, peak_reserved_mib=2)
        stage = dict(images=33, inputs_sha256="test")
        trial.validate_summary(info, "mask", stage)
        for field in (dict(settings=dict(settings, adaptive_mask=1)), dict(seconds=3.1), dict(mode="both"),
                      dict(batch_seconds=[3]), dict(batch_p95=1.), dict(peak_reserved_mib=.5),
                      dict(script_sha256="0"*64), dict(settings=dict(settings, seed=False))):
            with self.assertRaises(ValueError):
                trial.validate_summary(dict(info, **field), "mask", stage)
