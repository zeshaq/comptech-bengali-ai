"""Synthetic parser, assignment, calibration and one-use tests. No model access."""
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import printed_evidence as p


def little_set():
    images, items, refs = {}, [], []
    for variant in range(3):
        raw = f"synthetic test {variant}".encode()
        key = sha256(raw).hexdigest()
        item = dict(id=key, img=key + ".png", image_sha256=key, width=40, height=20)
        images[item["img"]] = raw
        items.append(item)
        fields = [["Test", "০৪"], ["Test", "০৭"], []][variant]
        style = dict(faint=False, small=True, bold=False, face="Serif")
        words = [dict(text=text, box=[i * 12, 0, i * 12 + 10, 10]) for i, text in enumerate(fields)]
        refs.append(dict(item, words=words, pair=0, slot=1, category="edit", label=" ".join(fields),
                         blank=variant == 2, variant=variant, style=style))
    return images, items, refs


def serial(rows):
    return b"".join(p.encode(row) for row in rows)


def detections(items, refs):
    return [dict(item, words=[dict(w, score=.5) for w in ref["words"]])
            for item, ref in zip(items, refs, strict=True)]


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.images, self.items, self.refs = little_set()
        self.rows = detections(self.items, self.refs)

    def test_one_to_one_threshold_and_text_independent_choices(self):
        gold = [dict(box=[x, 0, x + 10, 10]) for x in (0, 10)]
        wide = dict(box=[0, 0, 20, 10])
        self.assertEqual(p.match(gold, [wide, gold[0]]), ((0, 1), (1, 0)))
        self.assertEqual(p.match(gold, [wide]), ((0, 0),))
        self.assertEqual(p.match(gold, [dict(box=[0, 0, 21, 10])]), ())
        pred = self.rows[0]["words"]
        pred.insert(0, dict(pred[0], text="wrong", score=.01))
        result = p.reading(self.refs[0], "ok", pred)["counts"]
        self.assertEqual((result["extra"], result["located"], result["localized_exact"]), (1, 2, 1))
        self.assertEqual(result["line_joint"], 0)
        self.assertEqual(p.match(gold, [wide, *gold]), ((1, 0), (2, 1)))

    def test_assignment_against_exhaustive_search(self):
        rng = random.Random(581)
        for _ in range(30):
            def box():
                return dict(box=[rng.randrange(6), 0, rng.randrange(7, 20), 10])
            refs, predictions = [box() for _ in range(3)], [box() for _ in range(4)]
            options = []
            # Unique negative indices represent ignoring proposals.
            for indices in permutations(range(-4, 3), 4):
                edges = tuple((j, k) for j, k in enumerate(indices) if k >= 0)
                overlaps = [p.iou(predictions[j]["box"], refs[k]["box"]) for j, k in edges]
                if all(v >= .5 for v in overlaps):
                    options.append((-len(edges), -sum(overlaps), edges))
            self.assertEqual(p.match(refs, predictions), min(options)[2])

    def test_order_and_wrong_position(self):
        a, b = self.rows[0]["words"]
        for row in ([b, a], [dict(a, box=b["box"]), dict(b, box=a["box"])]):
            result = p.reading(self.refs[0], "ok", row)["counts"]
            self.assertEqual(result["line_located"], 1)
            self.assertEqual(result["line_joint"], 0)
            self.assertEqual(result["order_errors"], 1)
            self.assertEqual(result["inversions"], 1)
        self.assertEqual(p.reading(self.refs[0], "ok", [b, a])["counts"]["localized_exact"], 2)
        self.assertEqual(result["line_text"], 1)
        self.assertEqual(result["localized_exact"], 0)

    def test_digit_and_calibration_metrics(self):
        self.rows[0]["words"][1].update(text="04", score=1.0)
        self.rows[1]["words"][1].update(text="৭", score=0.)
        self.rows[2]["words"].append(dict(text="০", score=.97, box=[3, 3, 5, 5]))
        report, _ = p.evaluate(self.refs, serial(self.rows))
        c, cal = report["metrics"]["all"], report["calibration"]
        self.assertEqual((c["digit_words"], c["digit_exact"], c["digit_value"], c["digit_script_only"]), (2, 0, 1, 1))
        self.assertEqual((c["leading_words"], c["dropped_zero"], c["blank_digits"]), (2, 1, 1))
        self.assertEqual((c["blank_correct"], c["extra"], c["extra_digits"]), (0, 1, 1))
        self.assertEqual((cal["matched"], cal["wrong"], cal["extras"]), (4, 2, 1))
        self.assertEqual(cal["bins"][-1]["wrong"], 1)
        self.assertEqual(cal["bins"][-2]["extra"], 1)
        self.assertEqual((cal["wrong_score_mean"], cal["wrong_score_max"]), (.5, 1.))
        self.assertEqual((c["digit_errors"], c["value_errors"]), (2, 1))
        self.assertAlmostEqual(cal["brier"], .375)
        self.assertAlmostEqual(cal["ece"], .5)

    def test_joint_word_bootstrap_preserves_unequal_cluster_sizes(self):
        pairs = [(0, 1, 0)] * 4 + [(1, 0, 1)] * 6
        change = p.effect(pairs)
        self.assertEqual((change["groups"], change["n"], change["delta_pp"]), (2, 10, -20.))
        self.assertEqual(change["interval95_pp"], [-100., 100.])

    def test_empty_crop_and_blank_have_different_semantics(self):
        self.rows[0]["words"][0]["text"] = ""
        self.rows[2]["words"] = [self.rows[0]["words"][0]]
        report, _ = p.evaluate(self.refs, serial(self.rows))
        c = report["metrics"]["all"]
        self.assertEqual((c["located"], c["localized_exact"], c["empty_regions"]), (4, 3, 2))
        self.assertEqual((c["blank_regions"], c["blank_text"], c["blank_correct"]), (1, 0, 0))
        self.assertEqual(report["edits"]["all"]["context_correct"], 0)
        self.assertEqual(report["edits"]["all"]["target_both_correct"], 1)

    def test_positive_weight_groups_exclude_false_detections_on_blanks(self):
        regular = [dict(r, id="regular" + r["id"], pair=1) for r in self.refs[:2]]
        regular_rows = [dict(r, id="regular" + r["id"]) for r in self.rows[:2]]
        for ref in self.refs:
            ref["style"] = dict(ref["style"], bold=True)
        self.rows[2]["words"] = [self.rows[0]["words"][0]]
        report, _ = p.evaluate(self.refs + regular, serial(self.rows + regular_rows))
        metrics = report["metrics"]
        self.assertEqual(metrics["bold"]["joint_precision"], .8)
        self.assertEqual(metrics["regular_weight"]["joint_precision"], 1.)
        for key in ("positive_bold", "positive_regular_weight"):
            self.assertEqual(metrics[key]["blank"], 0)
            self.assertEqual(metrics[key]["joint_precision"], 1.)
            self.assertEqual(metrics[key]["joint_f1"], 1.)

    def test_scores_checked_before_float_rounding(self):
        source = serial(self.rows)
        for literal in (b"-1e-999", b"1.0000000000000001", b"1e-999", b"0.49999999999999999"):
            audit, _ = p.align(self.refs, source.replace(b"0.5", literal, 1))
            self.assertEqual(audit["malformed"], 1)
            self.assertFalse(audit["complete"])
        for literal in (b"0", b"1", b"0.5000", b"1e-200", b"0.9999999999999999"):
            report, _ = p.evaluate(self.refs, source.replace(b"0.5", literal, 1))
            self.assertTrue(report["audit"]["complete"])
            json.dumps(report, allow_nan=False)

    def test_malformed_boxes_scores_and_unknown_fields(self):
        for change in (dict(score=True), dict(score=-.1), dict(score=1.1), dict(text="x y"),
                       dict(text=9), dict(confidence=.4), dict(box=[0, 0, False, 1]),
                       dict(box=[-1, 1, 2, 3]), dict(box=[0, 0, 40, 21]), dict(box=[0., 0, 1, 2]),
                       dict(box=[0, 0, 0, 1])):
            word = dict(self.rows[0]["words"][0], **change)
            rows = self.rows[:2] + [dict(self.items[2], words=[word])]
            report, _ = p.evaluate(self.refs, serial(rows))
            self.assertEqual(report["audit"]["malformed"], 1)
            self.assertFalse(report["audit"]["complete"])
            self.assertEqual(report["metrics"]["all"]["blank_correct"], 0)

    def test_missing_repeated_error_and_changed_identity(self):
        for extra, failure in (([], "missing"), ([self.rows[2]] * 2, "duplicate"),
                               ([dict(self.items[2], error="ctc")], "error"),
                               ([dict(self.rows[2], width=21)], "identity_mismatch"),
                               ([dict(self.rows[2], image_sha256="wrong")], "identity_mismatch")):
            raw = serial(self.rows[:2] + extra) + b'{"id":"other"}\n{"k":1,"k":2}\n{bad}\n'
            report, _ = p.evaluate(self.refs, raw)
            audit = report["audit"]
            self.assertEqual((audit[failure], audit["unknown_id"], audit["malformed_json"]), (1, 1, 2))
            self.assertEqual(report["metrics"]["all"]["blank_correct"], 0)
        report, _ = p.evaluate(self.refs, serial(self.rows[::-1]))
        self.assertEqual(report["audit"]["out_of_order"], 2)
        self.assertFalse(report["audit"]["complete"])
        report, _ = p.evaluate(self.refs, b"")
        self.assertIsNone(report["calibration"]["brier"])
        self.assertEqual(report["metrics"]["all"]["missed"], 4)

    def test_lock_binding_and_same_bytes_only(self):
        manifest, labels = serial(self.items), serial(self.refs)
        models = [["alpha", "a" * 64], ["bravo", "b" * 64]]
        with TemporaryDirectory() as tmp, patch.multiple(p, MANIFEST=p.digest(manifest), REFERENCES=p.digest(labels)), \
                patch.object(p, "generate", return_value=(self.images, manifest, labels)):
            stage, runs = Path(tmp) / "stage", Path(tmp) / "runs"
            p.prepare(stage)
            runs.mkdir(mode=0o700)
            for wrong in ([], models * 2, [models[0]] * 2, [["../bad", "a" * 64]]):
                with self.assertRaises(ValueError):
                    p.lock(stage, wrong)
            lock = p.lock(stage, models)
            with self.assertRaises(FileExistsError):
                p.lock(stage, models)
            for index, (tag, checksum) in enumerate(models):
                folder = runs / tag
                folder.mkdir(mode=0o700)
                raw = serial(self.rows if index == 0 else [dict(item, words=[]) for item in self.items])
                info = dict(tag=tag, model_sha256=checksum, score_kind="ctc", input_sha256=p.MANIFEST,
                            predictions_sha256=p.digest(raw))
                (folder / "predictions.jsonl").write_bytes(raw)
                (folder / "summary.json").write_bytes(p.encode(info))
            with self.assertRaises(ValueError):
                p.score(stage, runs, "wrong")
            runs.chmod(0o750)
            with self.assertRaisesRegex(ValueError, "owner-only"):
                p.score(stage, runs, lock)
            runs.chmod(0o700)
            (runs / ".git").touch()
            with self.assertRaisesRegex(ValueError, "outside Git"):
                p.score(stage, runs, lock)
            (runs / ".git").unlink()
            for change in (dict(score_kind="wrong"), dict(input_sha256="wrong"),
                           dict(model_sha256=models[0][1]), dict(predictions_sha256="wrong")):
                (folder / "summary.json").write_bytes(p.encode(dict(info, **change)))
                with self.assertRaises(ValueError):
                    p.score(stage, runs, lock)
            (folder / "summary.json").write_bytes(p.encode(info))
            report = p.score(stage, runs, lock)
            self.assertEqual(report, p.score(stage, runs, lock))
            self.assertTrue(report["complete"])
            self.assertEqual(report["paired"]["metrics"]["line_joint"]["gained"], 2)
            self.assertEqual(report["paired"]["metrics"]["both_joint"]["delta_pp"], 100.)
            self.assertEqual(report["paired"]["metrics"]["localized_exact"]["gained"], 4)
            self.assertNotIn("Test", json.dumps(report))
            (folder / "summary.json").write_bytes(p.encode(info) + b" ")
            with self.assertRaisesRegex(ValueError, "already scored"):
                p.score(stage, runs, lock)
            (stage / "inputs" / self.items[0]["img"]).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                p.check(stage)

    @unittest.skipUnless(os.environ.get("CHECK_PRINTED_RENDER") == "1", "requires the locked render environment")
    def test_independent_render_and_visible_edit(self):
        from PIL import ImageChops
        pngs, manifest, refs = p.generate()
        self.assertEqual((len(pngs), p.digest(manifest), p.digest(refs)), (160, p.MANIFEST, p.REFERENCES))
        gold = [json.loads(line) for line in refs.splitlines()]
        self.assertEqual(sum(r["blank"] and r["style"]["bold"] for r in gold), 32)
        for bold in (False, True):
            positives = [r for r in gold if not r["blank"] and r["style"]["bold"] == bold]
            self.assertEqual((len(positives), sum(len(r["words"]) for r in positives)), (64, 288))
        for index, _, slot, texts, style, _ in p.designs():
            (a, boxes), (b, changed), (bg, _) = p.render(index, texts, style)
            for i, box in enumerate(boxes):
                if i != slot:
                    self.assertEqual(box, changed[i])
                    self.assertFalse(ImageChops.difference(a.crop(box), b.crop(box)).getbbox())
            for img, regions in ((a, boxes), (b, changed)):
                diff = ImageChops.difference(img, bg)
                for box in regions:
                    x, y, right, bottom = box
                    self.assertEqual(diff.crop(box).getbbox(), (0, 0, right - x, bottom - y))
                    diff.paste(0, box)
                self.assertFalse(diff.getbbox())


if __name__ == "__main__":
    unittest.main()
