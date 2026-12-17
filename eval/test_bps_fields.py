"""CPU checks on invented glyph masks, labels and responses only."""
from collections import Counter
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import bps_fields as f


def labels(refs):
    return (json.dumps(refs, ensure_ascii=False) + "\n").encode()


def examples():
    refs, rows = [], []
    for sheet, second, value in [(1, "leading", "০৩২"), (11, "ordinary", "৮৫০")]:
        for kind, text in [("isolated", "৭"), (second, value)]:
            for view in f.VIEWS:
                ref = "" if view == "blank" else text
                key = sha256(str(len(refs)).encode()).hexdigest()
                refs.append(dict(id=key, ref=ref, kind=kind, sheet=sheet, view=view))
                rows.append(dict(id=key, image_sha256=key, raw_hyp=ref, hyp=ref,
                                 tokens=2 if ref else 1, truncated=False))
    return refs, rows


class BpsFieldsTests(unittest.TestCase):
    def test_assign_every_sheet_without_reuse(self):
        masks = {w: dict.fromkeys(f.DIGITS[int(w in {1, 11}):]) for w in f.SHEETS}
        prior = {w: set() for w in f.SHEETS}
        prior[21].update(["৬", "১০১৮২"])
        items = f.plan(masks, prior)
        self.assertEqual(f.plan(masks, prior), items)
        self.assertEqual(Counter(w for w, _ in items), dict.fromkeys(f.SHEETS, 2))
        self.assertEqual(Counter(s for w, s in items), Counter(f.SINGLE + f.MULTI))
        self.assertEqual(len({(w, d) for w, s in items for d in s}), 164)
        self.assertEqual(sum(s.startswith("০") and len(s) == 3 for w, s in items), 20)
        for w, s in items:
            self.assertTrue(w % 5 and w % 10 == 1 and w not in f.bps.SHEETS)
            self.assertTrue(set(s) <= masks[w].keys())
            self.assertNotIn(s, prior[w])
            if len(s) > 1:
                self.assertFalse(any(s in other for other in prior[w]))
        with self.assertRaises(ValueError):
            f.assign(f.SINGLE, lambda w, s: False)

    @unittest.skipUnless(find_spec("cv2") and find_spec("numpy"), "needs render environment")
    def test_matched_ink_and_background(self):
        import numpy as np

        smudge = np.full((62, 41), 210, np.uint8)
        smudge[9:50, 8:34] = 0
        images = f.views([smudge] * 3, 5)
        background = images["blank"].astype(int)
        ink = {k: background - images[k] for k in f.VIEWS}
        self.assertTrue(np.array_equal(ink["normal"] > 0, ink["faint"] > 0))
        self.assertTrue(np.all(ink["normal"] >= ink["faint"]))
        for name, height in (("normal", 44), ("faint", 44), ("small", 17)):
            rows, cols = np.where(ink[name] > 0)
            self.assertEqual(rows.max() - rows.min() + 1, height)
            self.assertEqual(sum(np.diff(np.unique(cols)) > 1), 2)

    def test_private_reference_binding_and_changed_image(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "inputs"
            folder.mkdir()
            raw = b"synthetic"
            key = sha256(raw).hexdigest()
            item = dict(id=key, img=key + ".png", image_sha256=key)
            manifest, refs = labels(item), labels([dict(id=key)])
            (folder / "manifest.jsonl").write_bytes(manifest)
            (folder / item["img"]).write_bytes(raw)
            (root / "refs.json").write_bytes(refs)
            with self.assertRaises(ValueError):
                f.load(root)
            with patch.multiple(f, MANIFEST=sha256(manifest).hexdigest(), REFERENCES=sha256(refs).hexdigest()):
                self.assertEqual(f.load(root)[0], [item])
                for path in (folder / item["img"], root / "refs.json", folder / "manifest.jsonl"):
                    original = path.read_bytes()
                    path.write_bytes(b"changed")
                    with self.assertRaises(ValueError):
                        f.load(root)
                    path.write_bytes(original)

    def test_caps_empty_digit_script_and_extra_text(self):
        refs, rows = examples()
        for index, text in ((0, "7"), (4, "৩২"), (5, "নং০৩২"), (14, "")):
            rows[index].update(raw_hyp=text, hyp=text)
        rows[3].update(truncated=True, tokens=256)
        with patch.object(f, "REFERENCES", sha256(labels(refs)).hexdigest()):
            stats = f.score(refs, rows)["counts"]
        self.assertEqual(stats["isolated"]["normal"]["script_only"], 1)
        self.assertEqual(stats["leading"]["normal"]["dropped_prefix"], 1)
        self.assertEqual(stats["ordinary"]["groups"]["small_omitted"], 1)
        self.assertEqual(stats["leading"]["faint"]["exact"], 0)
        self.assertEqual(stats["leading"]["faint"]["digits_exact"], 1)
        self.assertEqual(stats["all"]["blank"]["exact"], 3)
        self.assertEqual(stats["all"]["groups"]["all_four"], 1)
        self.assertEqual(stats["all"]["positive"]["digits_value"], 10)

    def test_compare_whole_sheets_and_fail_closed_on_order(self):
        refs, base = examples()
        trial = [r.copy() for r in base]
        base[0].update(raw_hyp="", hyp="", tokens=1)
        trial[4].update(raw_hyp="", hyp="", tokens=1)
        with patch.object(f, "REFERENCES", sha256(labels(refs)).hexdigest()):
            paired = f.score(refs, trial, base)["paired"]
            positive = paired["all"]["positive"]
            self.assertEqual((positive["gained"], positive["lost"], positive["tied_sheets"]), (1, 1, 2))
            self.assertEqual(positive["interval95_pp"], [0., 0.])
            self.assertEqual(paired["leading"]["all_four"]["delta_pp"], -100.)
            for bad in (trial[:-1], trial[::-1], [dict(trial[0], truncated=True)] + trial[1:]):
                with self.assertRaises(ValueError):
                    f.score(refs, bad)
            with self.assertRaises(ValueError):
                f.score(refs[::-1], trial)
