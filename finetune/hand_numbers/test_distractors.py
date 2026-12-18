"""Synthetic fixtures and installed fonts only. No raw, model or evaluation inputs."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import distractors as d
import repeat_distractors as repeat
import intruder_distractors as intruder


def mask(n):
    shape = np.zeros((48, 32+n), dtype=np.uint8)
    shape[0:5] = 236
    shape[20:25] = 129
    shape[:, n:n+6] = 255
    return shape


class TrainingPairs(unittest.TestCase):
    def test_stratified_schedule(self):
        order = d.r.plan({i: dict.fromkeys(range(10)) for i in range(281)})
        plan = list(d.schedule(order))
        self.assertEqual(plan, list(d.schedule(order)))
        self.assertEqual([i for i, _ in plan], [i for i, (_, y, _) in enumerate(order) if y])
        self.assertEqual(Counter(k for i, k in plan), d.COUNTS)
        per_sheet, per_style = Counter(), Counter()
        for i, k in plan:
            sheet, word, style = order[i]
            per_sheet[sheet, len(word), k] += 1
            per_style[k, style] += 1
        for s in range(281):
            for n in range(1, 7):
                self.assertEqual([per_sheet[s, n, k] for k in ("hand", "ascii", "latin", "symbol")],
                                 [16, 8, 4, 4] if n <= 2 else [20, 10, 5, 5])
        for k in d.COUNTS:
            counts = [per_style[k, s] for s in range(8)]
            self.assertLessEqual(max(counts)-min(counts), 1)

    def test_filename_check_precedes_file_open(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for pool in ("train", "validation", "test"):
                for cls in range(47):
                    (root/pool/f"{cls:02d}").mkdir(parents=True)
            good = root/"train/00/img2_cropped_0.jpg"
            good.write_bytes(b"synthetic")
            (root/"test/00/img2_cropped_0(1).jpg").write_bytes(good.read_bytes())
            (root/"validation/00/img9_cropped_0.jpg").symlink_to(good)
            with patch.object(d.r, "digest", wraps=d.r.digest) as hasher:
                rows = d.letter_names(root, {2})
                self.assertEqual(hasher.call_count, 2)
            self.assertEqual(len(d.distinct(rows, set())), 1)
            with self.assertRaises(ValueError):
                d.distinct(rows, {rows[0]["sha256"]})
            for change in (dict(sha256="changed"), dict(sheet=12), dict(cls=7)):
                with self.assertRaises(ValueError):
                    d.distinct([rows[0], dict(rows[0], **change)], set())
            with self.assertRaises(ValueError):
                d.letter_names(root, {9})
            (root/"train/00/img2_cropped_1.jpg").touch()
            with self.assertRaises(ValueError):
                d.letter_names(root, {2})

    def test_licensed_printed_masks(self):
        banks = d.fonts()
        unique = set()
        for kind, alphabet in d.PRINT.items():
            self.assertFalse(set(alphabet) & set("০১২৩৪৫৬৭৮৯"))
            for face in d.FONTS:
                bank = banks[kind, face]
                self.assertEqual(set(bank), set(alphabet))
                for m in bank.values():
                    self.assertGreater(np.count_nonzero(m >= 64), 12)
                    unique.add((m.shape, sha256(m).digest()))
        self.assertEqual(len(unique), sum(map(len, banks.values())))
        with patch.object(d, "LICENSE_SHA", "0"*64), self.assertRaises(ValueError):
            d.fonts()

    def test_proportional_fit(self):
        for shape in ((40, 80), (80, 40), (62, 36)):
            a = d.fitted(np.full((40, 40), 255, np.uint8), shape)
            y, x = np.nonzero(a)
            self.assertEqual(a.shape, shape)
            self.assertEqual(1+x.max()-x.min(), min(shape))
            self.assertEqual(1+y.max()-y.min(), min(shape))
            self.assertEqual(x.max()+x.min(), shape[1]-1)
            self.assertEqual(y.max()+y.min(), shape[0]-1)

    def test_field_pair_visibility_and_background(self):
        bank = {j: mask(j) for j in range(12)}
        for i in range(32):
            originals = [np.fliplr(mask(i % 9)) for _ in range(1+i%6)]
            _, pos, expected = d.r.render(originals, i%8, i)
            image, keys, spec = d.matched(originals, i%8, i, pos, bank, Counter())
            self.assertEqual(len(set(keys)), len(originals))
            self.assertGreaterEqual(spec["min_visible"], 12)
            self.assertEqual(spec, dict(expected, min_visible=spec["min_visible"]))
            change = image != pos
            for _, (x, y, a, b) in spec["boxes"]:
                self.assertTrue(change[y:b, x:a].any())
            for _, (x, y, a, b) in spec["boxes"]:
                change[y-2:b+2, x-2:a+2] = False
            self.assertFalse(change.any())
            again = d.matched(originals, i%8, i, pos, bank, Counter())
            self.assertTrue(np.array_equal(image, again[0]))
            self.assertEqual((keys, spec), again[1:])
        with self.assertRaisesRegex(ValueError, "Positive replay"):
            d.matched(originals, i%8, i, 255-pos, bank, Counter())
        with self.assertRaisesRegex(ValueError, "No visible"):
            d.matched(originals, i%8, i, pos, {0: np.zeros((20, 20), np.uint8)}, Counter())
        with self.assertRaisesRegex(ValueError, "Too few"):
            d.matched(originals, i%8, i, pos, {0: mask(0)}, Counter())

    def test_preflight_privacy(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            stage = root / "child"
            args = root, root, root, stage
            (root/".git").mkdir()
            with self.assertRaisesRegex(ValueError, "outside Git"):
                d.prepare(*args)
            (root/".git").rmdir()
            stage.mkdir(mode=0o700)
            with self.assertRaisesRegex(ValueError, "new destination"):
                d.prepare(*args)
            (stage/"train").mkdir(mode=0o700)
            (stage/"train/bad").symlink_to(root/"outside")
            with self.assertRaisesRegex(ValueError, "stage entry"):
                d.prepare(*args, verify=True)
            root.chmod(0o755)
            with self.assertRaisesRegex(ValueError, "private directory"):
                d.prepare(*args, verify=True)

    def test_positive_alignment_and_pin(self):
        order = [(3, (0,), 0), (3, (), 1), (3, (9, 5), 3)]
        with TemporaryDirectory() as tmp, patch.object(d.r, "N", 3):
            root = Path(tmp)
            np.save(root/"targets", np.array([[1,0,0,0,0,0], [0]*6, [10,6,0,0,0,0]], dtype="<i4"))
            np.save(root/"lengths", np.array([1,0,2], dtype="<i4"))
            np.save(root/"varied", np.zeros((3, 48, 288), np.uint8))
            manifest = root/"hashes.json"
            manifest.write_bytes(d.r.encode(dict(sha256={p.name:d.r.digest(p) for p in root.glob("*.npy")})))
            with patch.object(d, "POSITIVE", d.r.digest(manifest)):
                _, indices = d.load_positive(root, order)
                self.assertEqual(indices.tolist(), [0, 2])
                self.assertEqual(indices.dtype.str, "<u4")
                with self.assertRaises(ValueError):
                    d.load_positive(root, list(reversed(order)))
                (root/"varied.npy").write_bytes(b"broken")
                with self.assertRaises(ValueError):
                    d.load_positive(root, order)

    def test_miniature_array_and_private_ledger(self):
        digits = {3: {0: np.fliplr(mask(0))}}
        order = [(3, (0,), 0), (3, (), 1), (3, (0,0), 3)]
        varied = [d.r.render([digits[3][0]] * len(y), style, i)[1]
                  for i, (_, y, style) in enumerate(order)]
        letters = {3: {j: mask(j) for j in range(8)}}
        indices = np.array([0, 2], dtype="<u4")
        with TemporaryDirectory() as tmp, patch.object(d, "N", 2), patch.object(d, "COUNTS", {"hand": 2}), \
             patch.object(d, "schedule", return_value=[(0, "hand"), (2, "hand")]):
            root = Path(tmp)
            args = root, order, varied, indices, letters, digits, {}, b"a", b"b"
            report = d.process(*args, False)
            self.assertEqual(report, d.process(*args, True))
            self.assertEqual(report["unique"], 2)
            self.assertEqual({p.name for p in (root/"train").iterdir()}, {"distractors.npy", "hashes.json"})
            spec = json.loads((root/"train/hashes.json").read_bytes())
            self.assertEqual(spec["indices"], sha256(indices.tobytes()).hexdigest())
            self.assertEqual(spec["n"], 2)
            self.assertEqual(spec["positives"], d.POSITIVE)
            with self.assertRaises(ValueError):
                d.process(root, order, varied, indices[::-1], *args[4:], True)
            pair = np.load(root/"train/distractors.npy", mmap_mode="r+")
            pair[0, 0, 0] ^= 1
            pair.flush()
            with self.assertRaises(ValueError):
                d.process(*args, True)


class MatchedVariants(unittest.TestCase):
    def setUp(self):
        self.bank = {k: mask(k) for k in range(10)}

    def original(self, word):
        masks = [np.fliplr(mask(k)) for k in word]
        positive = d.r.render(masks, 7, 43)[1]
        old, keys, spec = d.matched(masks, 7, 43, positive, self.bank, Counter())
        row = json.loads(d.r.encode(dict(positive=43, glyphs=keys, **spec)))
        return masks, positive, old, row

    def test_repeats_and_unchanged_slots(self):
        for word in ((1,), (0,1,2), (0,0), (0,1,2,3,2,1), (5,5,5,2,2,5)):
            originals, positive, old, row = self.original(word)
            image, new, fallback = repeat.repeat_row(word, originals, self.bank, row, old)
            self.assertEqual(fallback, 0)
            self.assertEqual(new["glyphs"], [row["glyphs"][word.index(k)] for k in word])
            self.assertEqual(np.array_equal(old, image), len(set(word)) == len(word))
            for i, x in enumerate(word):
                for j, y in enumerate(word):
                    self.assertEqual(x == y, new["glyphs"][i] == new["glyphs"][j])
            if len(word) > 1:
                changed = dict(row, glyphs=[row["glyphs"][0]]*len(word))
                with self.assertRaisesRegex(ValueError, "Invalid original"):
                    repeat.repeat_row(word, originals, self.bank, changed, old)

    def test_exact_one_intrusion_before_blur(self):
        word = (4, 4, 5, 4)
        masks, pos, old, row = self.original(word)
        _, matched, _ = repeat.repeat_row(word, masks, self.bank, row, old)
        for index in range(len(word)):
            image, item = intruder.replacement(masks, pos, self.bank, matched, index)
            self.assertEqual(item["intruder"], index)
            key = matched["glyphs"][index]
            replace = list(masks)
            replace[index] = d.fitted(self.bank[key], masks[index].shape)
            self.assertTrue(np.array_equal(image, d.r.render(replace, 7, 43)[1]))
            x, y, a, b = matched["boxes"][index][1]
            delta = image != pos
            self.assertTrue(delta[y:b, x:a].any())
            delta[y-2:b+2, x-2:a+2] = False
            self.assertFalse(delta.any())
        with self.assertRaises(ValueError):
            intruder.replacement(masks, pos, self.bank, matched, -1)
        with self.assertRaises(ValueError):
            intruder.replacement(masks[:1], pos, self.bank, matched, 0)

    def test_slot_sampling_balance(self):
        order = d.r.plan({i: dict.fromkeys(range(10)) for i in range(281)})
        chosen = intruder.choose(order)
        self.assertEqual(chosen, intruder.choose(order))
        cells, counts, styles, lengths, kinds = [Counter() for _ in range(5)]
        for j, (i, kind) in enumerate(d.schedule(order)):
            _, word, style = order[i]
            length = len(word)
            if length > 1:
                cells[length, kind, style] += 1
            if j in chosen:
                self.assertTrue(length > 1 and 0 <= chosen[j] < length)
                counts[length, kind, style] += 1
                styles[style] += 1
                lengths[length] += 1
                kinds[kind] += 1
        self.assertEqual(len(chosen), 26976)
        self.assertTrue(all(abs(n - 2*counts[k]) <= 1 for k, n in cells.items()))
        self.assertEqual(styles, dict.fromkeys(range(8), 3372))
        self.assertEqual(lengths, {2:4496, 3:5620, 4:5620, 5:5620, 6:5620})
        self.assertEqual(kinds, dict(hand=13488, ascii=6744, latin=3372, symbol=3372))


if __name__ == "__main__":
    unittest.main()
