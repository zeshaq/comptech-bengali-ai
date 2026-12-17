"""Synthetic development-only fixtures. No model, font, or real stage required."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import printed_development as dev
from printed_evidence import IDENTITY, digest, encode


def reference(key, *texts):
    ident = digest(key)
    words = [dict(box=[10 * i, 0, 10 * i + 8, 10], text=t) for i, t in enumerate(texts)]
    return dict(id=ident, img=ident + ".png", image_sha256=ident, width=80, height=10,
                words=words, label=" ".join(texts), blank=not words)


def identity(r):
    return {k: r[k] for k in IDENTITY}


def answer(r):
    return dict(identity(r), words=[dict(w, score=1) for w in r["words"]])


def score(refs, rows):
    return dev.evaluate(refs, b"".join(map(encode, rows)))


class DevelopmentTest(unittest.TestCase):
    def test_line_and_word_slices(self):
        refs = [reference(b"a", "কো"), reference(b"b", "10"), reference(b"blank"),
                reference(b"c", "ক্ষ", "Foo", "০৯", "09-", "x", "y", "z")]
        rows = list(map(answer, refs))
        rows[0]["words"][0]["text"] = "ক\u09c7\u09be"
        result = score(refs, rows)
        lines, words = result["metrics"], result["words"]
        self.assertTrue(result["complete"])
        self.assertEqual([lines[k]["images"] for k in
                          ("all", "positive", "blank", "single_word", "multi_word", "bn", "en", "mixed")],
                         [4, 3, 1, 2, 1, 1, 1, 1])
        self.assertEqual([words[k]["gold"] for k in
                          ("all", "single_word", "multi_word", "bengali", "latin", "neutral", "conjunct",
                           "digits", "bengali_digits", "ascii_digits", "leading_zero", "pure_leading_zero")],
                         [9, 2, 7, 3, 4, 2, 1, 3, 1, 2, 2, 1])
        self.assertEqual([lines["all"][k] for k in
                          ("localized_exact", "raw_localized_exact", "line_joint", "raw_line_joint", "nfc_changed")],
                         [9, 8, 3, 2, 1])
        self.assertEqual(words["bengali"]["raw_localized_exact"], 2)
        self.assertEqual(result["calibration"]["brier"], 0)

    def test_unmatched_and_high_confidence(self):
        refs = [reference(b"x", "০৮", "004", "ক্ষ", "Z"), reference(b"blank")]
        rows = list(map(answer, refs))
        words = rows[0]["words"]
        words.pop()
        for w, text, probability in zip(words, ("08", "04", ""), (.9, .99, .89), strict=True):
            w.update(text=text, score=probability)
        rows[1]["words"] = [dict(words[0], score=1)]
        result = score(refs, rows)
        c, slices, cal = result["metrics"]["all"], result["words"], result["calibration"]
        self.assertEqual([c[k] for k in ("digit_exact", "digit_value", "digit_script_only", "dropped_zero")],
                         [0, 1, 1, 1])
        self.assertEqual([c[k] for k in ("missed", "blank_correct", "blank_digits", "extra_ge99")], [1, 0, 1, 1])
        for counts in (c, slices["all"]):
            self.assertEqual([counts[k] for k in ("matched_ge90", "wrong_ge90", "matched_ge99", "wrong_ge99")],
                             [2, 2, 1, 1])
        self.assertEqual([cal[k] for k in ("matched", "wrong", "extras", "wrong_score_max")], [3, 3, 1, .99])
        self.assertEqual([slices["conjunct"][k] for k in ("cp_err", "cp_ref", "g_err", "g_ref")], [3, 3, 1, 1])
        self.assertIsNone(slices["latin"]["matched_ger"])
        self.assertEqual(slices["latin"]["joint_recall"], 0)

    def test_order_and_localization(self):
        ref = reference(b"ab", "A", "B")
        row = answer(ref)
        a, b = row["words"]
        a["box"], b["box"] = b["box"], a["box"]
        c = score([ref], [row])["metrics"]["all"]
        self.assertEqual([c[k] for k in ("raw_line_text", "line_text", "line_joint", "raw_line_joint",
                                         "raw_localized_exact", "inversions")], [1, 1, 0, 0, 0, 1])
        row = answer(ref)
        row["words"].reverse()
        c = score([ref], [row])["metrics"]["all"]
        self.assertEqual([c[k] for k in ("localized_exact", "raw_localized_exact", "line_joint")], [2, 2, 0])

    def test_defective_records_fail_closed(self):
        refs = [reference(bytes([i]), "A") for i in range(4)] + [reference(b"blank")]
        a, b, c, d, _ = map(answer, refs)
        b["words"][0]["score"] = True
        raw = b"not-json\n" + b"".join(map(encode, [a, a, b, dict(c, width=3), {"id": []},
                                                       dict(identity(d), error="private detail")]))
        result = dev.evaluate(refs, raw)
        self.assertFalse(result["complete"])
        self.assertNotIn("private detail", json.dumps(result))
        for key in ("duplicate", "identity_mismatch", "error", "missing", "malformed", "unknown_id", "malformed_json"):
            self.assertEqual(result["audit"][key], 1)
        self.assertEqual(result["metrics"]["blank"]["blank_correct"], 0)
        self.assertEqual(result["words"]["all"]["missed"], 4)


class ReceiptsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.stage, self.run = Path(tmp.name) / "stage", Path(tmp.name) / "run"
        self.stage.mkdir(mode=0o700)
        self.run.mkdir(mode=0o700)
        self.inputs = self.stage / "dev/inputs"
        self.inputs.mkdir(parents=True)
        ref = reference(b"fake image", "x")
        self.image = self.inputs / ref["img"]
        self.image.write_bytes(b"fake image")
        labelled, blind = encode(ref), encode(identity(ref))
        (self.inputs.parent / "manifest.jsonl").write_bytes(labelled)
        (self.inputs / "manifest.jsonl").write_bytes(blind)
        split = dict(manifest_sha256=digest(labelled), inputs_sha256=digest(blind), images=1, words=1)
        summary = encode(dict(splits=dict(dev=split)))
        (self.stage / "summary.json").write_bytes(summary)
        self.enterContext(patch.object(dev, "FULL", digest(summary)))
        self.model = "1" * 64
        raw = encode(answer(ref))
        (self.run / "predictions.jsonl").write_bytes(raw)
        self.summary = dict(tag="trial", model_sha256=self.model, score_kind="ctc", input_sha256=digest(blind),
                            predictions_sha256=digest(raw), optional_metadata="sensitive")

    def run_score(self, **overrides):
        (self.run / "summary.json").write_bytes(encode(dict(self.summary, **overrides)))
        return dev.score(self.stage, self.model, self.run)

    def test_run_identity(self):
        result = self.run_score()
        self.assertTrue(result["complete"])
        self.assertNotIn("sensitive", json.dumps(result))
        for key in ("tag", "score_kind", "model_sha256", "input_sha256", "predictions_sha256"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.run_score(**{key: "../wrong"})
        (self.run / "predictions.jsonl").write_bytes(b"")
        with self.assertRaises(ValueError):
            self.run_score()

    def test_reject_public_run_or_linked_input(self):
        self.run.chmod(0o755)
        with self.assertRaises(ValueError):
            self.run_score()
        self.run.chmod(0o700)
        backup = self.image.rename(self.stage / "other")
        self.image.symlink_to(backup)
        with self.assertRaises(ValueError):
            self.run_score()

    def test_modified_stage(self):
        for path in (self.image, self.inputs / "manifest.jsonl", self.inputs.parent / "manifest.jsonl",
                     self.stage / "summary.json"):
            raw = path.read_bytes()
            path.write_bytes(raw + b" ")
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.run_score()
            path.write_bytes(raw)
        (self.inputs / "extra").touch()
        with self.assertRaises(ValueError):
            self.run_score()


if __name__ == "__main__":
    unittest.main()
