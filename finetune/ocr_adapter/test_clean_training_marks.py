"""Temporary ledgers, generated opacity masks and invented training rows only."""
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import clean_training_marks as marks


class Guards(unittest.TestCase):
    def test_private_approval_and_holds(self):
        with TemporaryDirectory() as tmp:
            review, control = Path(tmp) / "review", Path(tmp) / "control"
            control.write_bytes(b"synthetic")
            rows = []
            for i in range(14):
                hashes = [f"{i * 3 + j:064x}" for j in range(2 if i == 0 else int(i < 12))]
                rows.append(dict(sheet=1002 + i * 10, source_class=50,
                                 decision="remove_components" if hashes else "hold",
                                 sha256_u8_binary=hashes))
            notes = dict(control_replay_sha256=marks.digest(control), train_manifest_sha256=marks.bps.TRAIN_SHA,
                         treatment_manifest_sha256_if_generated=marks.TREATMENT, decisions=rows,
                         source_credit="invented")
            review.write_text(json.dumps(notes))
            sheets = {r["sheet"] for r in rows}
            with self.assertRaisesRegex(ValueError, "unrecognized"):
                marks.approvals(review, control, sheets)
            with patch.object(marks, "CONTROL", marks.digest(control)):
                with patch.object(marks, "REVIEW", marks.digest(review)):
                    arms, _ = marks.approvals(review, control, sheets)
                    self.assertEqual(sum(not value for value in arms.values()), 2)
                    with self.assertRaisesRegex(ValueError, "decision"):
                        marks.approvals(review, control, set())
                rows[-1]["decision"] = "remove_components"
                review.write_text(json.dumps(notes))
                with patch.object(marks, "REVIEW", marks.digest(review)), self.assertRaisesRegex(ValueError, "decision"):
                    marks.approvals(review, control, sheets)

    def test_reserved_sheets_fail_before_source_access(self):
        for writer in (1000, 1001, *marks.bps.SHEETS):
            sheets = {1002 + i * 10 for i in range(280)} | {writer}
            with self.assertRaisesRegex(ValueError, "approved training"):
                marks.inventory(None, sheets)

    def test_no_stage_on_error_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out"
            with patch.object(marks, "generate", side_effect=ValueError("failed replay")):
                with self.assertRaisesRegex(ValueError, "failed replay"):
                    marks.prepare(None, None, None, None, dest)
            self.assertFalse(dest.exists())
            with patch.object(marks, "generate", return_value=({}, b"test", {"one.jpg": b"image"})):
                marks.prepare(None, None, None, None, dest)
                self.assertEqual(dest.stat().st_mode & 0o777, 0o700)
                self.assertEqual({p.name for p in dest.iterdir()}, {"manifest.jsonl", "one.jpg"})
                with self.assertRaisesRegex(ValueError, "fresh private"):
                    marks.prepare(None, None, None, None, dest)
                (dest / ".git").mkdir()
                with self.assertRaisesRegex(ValueError, "fresh private"):
                    marks.prepare(None, None, None, None, dest / "inside")


@unittest.skipUnless(find_spec("cv2") and find_spec("numpy"), "requires NumPy and OpenCV")
class Marks(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np = np
        self.builder = marks.renderer()
        self.opacity = np.zeros((40, 55), np.float32)
        self.opacity[3:32, :24] = .60
        self.opacity[5:38, 36:41] = .90
        self.opacity[2:4, 47:54] = .50
        self.hashes = {sha256((self.opacity == value).astype(np.uint8).tobytes()).hexdigest()
                       for value in (.60, .50)}
        self.words = [[59, 59], [10, 47]]
        self.glyphs = {59: self.opacity, 10: self.opacity.copy(), 47: self.opacity.copy()}

    def test_explicit_hashes_even_when_larger_than_retained_digit(self):
        before = self.opacity.copy()
        result = marks.erase(self.opacity, self.hashes)
        self.assertTrue(self.np.array_equal(before, self.opacity))
        self.assertEqual(before.shape, result.shape)
        self.assertTrue(self.np.array_equal(result, self.np.where(before == .9, before, 0)))
        remaining = sha256((before == .9).astype(self.np.uint8).tobytes()).hexdigest()
        for wrong in (set(), {"unknown"}, self.hashes | {remaining}):
            with self.assertRaisesRegex(ValueError, "unknown"):
                marks.erase(self.opacity, wrong)

    def test_replay_geometry_and_rng_with_repeats(self):
        for seed in (0, 1, 42, 1217):
            rng, copy = random.Random(seed), random.Random(seed)
            raw, altered, shape, q = marks.render_pair(self.builder, rng, self.glyphs, {59: self.hashes}, self.words)
            baseline = self.builder.render(copy, self.glyphs, self.words)
            self.assertEqual(q, copy.randint(70, 95))
            self.assertEqual(rng.getstate(), copy.getstate())
            self.assertNotEqual(raw, altered)
            self.assertEqual(baseline.shape, shape)
            first, same, *_ = marks.render_pair(self.builder, random.Random(seed), self.glyphs, {}, self.words)
            self.assertEqual(raw, first)
            self.assertEqual(raw, same)

    def test_control_advances_and_complete_target(self):
        order = [1002 + i * 10 for i in range(15)]
        rank = {sheet: i for i, sheet in enumerate(order)}
        original = random.Random(42)
        for _ in range(3):
            original.getrandbits(32)
        writer = original.choice(order)
        files = {writer: {c: [c] for c in range(60)}}
        for choices in files[writer].values():
            original.choice(choices)
        if original.random() < .45:
            kinds = ["num"] * original.randint(1, 4)
        else:
            kinds = [original.choice(["num", "let", "let"]) for _ in range(original.randint(2, 6))]
        words = [self.builder.token(original, kind) for kind in kinds]
        row = dict(writer=str(writer), ref=self.builder.text(words))
        entry = dict(advance_32bit=3, first_sheet=True,
                     pre_render_sha256=sha256(repr(original.getstate()).encode()).hexdigest())

        def replay(item, ledger):
            return marks.tokens(self.builder, random.Random(42), item, ledger, rank, files, lambda w, c: True)

        self.assertEqual(replay(row, entry), words)
        with self.assertRaisesRegex(ValueError, "target"):
            replay(dict(row, ref=row["ref"] + "৮"), entry)
        with self.assertRaises(ValueError):
            replay(row, dict(entry, advance_32bit=4))

    def test_reject_shifted_placement_and_remote_edits(self):
        with patch.object(marks, "erase", return_value=self.opacity[:, :20]):
            with self.assertRaisesRegex(ValueError, "placement"):
                marks.render_pair(self.builder, random.Random(10), self.glyphs, {59: self.hashes}, self.words)

        def patched(rng, masks, words):
            image = self.builder.render(rng, masks, words)
            if masks is not self.glyphs:
                image[0, 0] = 0
            return image

        with self.assertRaisesRegex(ValueError, "outside"):
            marks.render_pair(SimpleNamespace(render=patched), random.Random(3), self.glyphs,
                              {59: self.hashes}, self.words)


if __name__ == "__main__":
    unittest.main()
