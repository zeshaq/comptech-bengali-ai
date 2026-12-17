"""Constructed study 63 scoring checks. No development data or reader calls."""
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if __package__:
    from . import type63_metrics as m
else:
    import type63_metrics as m


def ref(label="০2a৯B", focus=3):
    box = [5, 2, 55, 22]
    return dict(id="f"*64, img="f"*64+".png", image_sha256="f"*64, width=64, height=24,
                label=label, focus=focus, slots=[i for i, c in enumerate(label) if c.isalpha()],
                kind="code", leading=label[0] in ("0", "০"), words=[dict(text=label, box=box)], extent=box)


def word(text, score=".99", box=None):
    return dict(text=text, score=Decimal(score), box=box or [5, 2, 55, 22])


class Outcomes(unittest.TestCase):
    def test_scripts_and_values(self):
        c = m.events(ref(), [word("0২a9B")])
        for name in ("script_only", "digits_value", "script_change", "focal_value", "focal_crossed",
                     "high_wrong", "high_script_only", "leading_value"):
            self.assertTrue(c[name])
        self.assertFalse(c["leading_exact"] or c["digits_exact"] or c["focal_exact"])
        self.assertEqual((c["bengali_crossed"], c["ascii_crossed"], c["bengali_crossed_value_error"]),
                         (2, 1, 0))
        c = m.events(ref(), [word("০3a4B", ".989999")])
        self.assertFalse(c["high_wrong"] or c["focal_value"] or c["script_only"])
        self.assertEqual((c["bengali_crossed_value_error"], c["ascii_same_script_wrong"]), (1, 1))

    def test_single_changes_and_focal(self):
        c = m.events(ref(), [word("০2A৯B")])
        self.assertTrue(c["single_letter_change"] and c["single_case_change"] and c["focal_exact"])
        self.assertEqual((c["digits_exact"], c["letters_exact"], c["case_changes"]), (True, 1, 1))
        c = m.events(ref(), [word("০20৯B")])
        self.assertTrue(c["single_letter_to_digit"] and c["single_letter_change"])
        self.assertFalse(c["digits_exact"])
        c = m.events(ref(), [word("০2aXB")])
        self.assertEqual((c["bengali_nondigit"], c["single_digit_change"], c["letters_exact"]), (1, 1, 2))
        self.assertFalse(c["single_letter_change"] or c["focal_exact"])
        self.assertFalse(m.events(ref(), [word("০2A৯b")])["single_letter_change"])

    def test_missing_or_short_retains_exposure(self):
        for words in ([], [word("")], [word("2a৯B")], [word("০2a৯B", box=[0, 0, 4, 5])]):
            c = m.events(ref(), words)
            self.assertEqual((c["focal_unaligned"], c["letters_unaligned"], c["ascii_unaligned"],
                              c["bengali_unaligned"]), (True, 2, 1, 2))
            self.assertFalse(c["exact"] or c["focal_exact"] or c["bengali_crossed"])
        self.assertTrue(m.events(ref(), [word("2a৯B")])["dropped_zero_only"])
        partial = m.events(ref(), [word("০2a৯B", box=[5, 2, 30, 22])])
        self.assertTrue(partial["exact"] and partial["extent_changed"])
        with self.assertRaises(ValueError):
            m.events(ref(), [word("a"), word("b")])

    def test_binding_and_stream(self):
        row = {k: ref()[k] for k in m.panel.ink.KEYS}
        row["words"] = [dict(text=ref()["label"], box=ref()["extent"], score=.99)]
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"observations.jsonl"
            def write(item):
                raw = (json.dumps(item)+"\n").encode()
                path.write_bytes(raw)
                return sha256(raw).hexdigest()
            pin = write(row)
            x = m.counts(m.outcomes([ref()], path, pin))
            self.assertEqual((x["n"], x["high"], x["exact"]), (1, 1, 1))
            with self.assertRaisesRegex(ValueError, "count"):
                m.outcomes([ref(), ref()], path, pin)
            with self.assertRaisesRegex(ValueError, "hash"):
                m.outcomes([ref()], path, "0"*64)
            for bad in (dict(row, width=64.), dict(row, id="a"), dict(row, label="extra"),
                        dict(row, words=[dict(row["words"][0], score=float("nan"))])):
                with self.assertRaises(ValueError):
                    m.outcomes([ref()], path, write(bad))
            with self.assertRaisesRegex(ValueError, "paired"):
                m.score(tmp, m.PACK, {}, pins={}, arms=m.ARMS)


class GroupWeights(unittest.TestCase):
    def test_groups_have_equal_weight_despite_different_counts(self):
        boot = m.Bootstrap([{"group": g} for g in "baaa"])
        a = np.array([[1, 1, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0]])
        r = boot.compare([0, 1, 2, 3], a, 1-a)
        self.assertEqual((r["n"], r["before"], r["after"], r["gained"], r["lost"]), (12, 3, 9, 9, 3))
        self.assertEqual((r["before_pct"], r["after_pct"], r["delta_pp"]), (50, 50, 0))
        self.assertEqual((r["group_up"], r["group_down"], r["group_tied"]), (1, 1, 0))
        self.assertEqual(r["interval_pp"], [-100., 100.])
        subset = boot.compare([0], a[:1], 1-a[:1])
        self.assertEqual(subset["interval_pp"], [-100., -100.])
        self.assertLess(subset["draws"], m.DRAWS)

    def test_whole_source_replay(self):
        names = "bccaabc"
        boot = m.Bootstrap([{"group": g} for g in names])
        after = np.array([[0, 1], [0, 0], [0, 0], [1, 1], [1, 0], [1, 1], [1, 0]])
        out = boot.compare(list(range(len(names))), 1-after, after)
        grouped = np.array([(2*after[np.array(list(names)) == c]-1).mean() for c in "abc"])
        sampled = np.random.Generator(np.random.PCG64(6301)).integers(0, 3, size=(2000, 3))
        expected = np.percentile(100*grouped[sampled].mean(axis=1), (2.5, 97.5))
        np.testing.assert_allclose(out["interval_pp"], expected)
        self.assertAlmostEqual(out["delta_pp"], 100*grouped.mean())


def examples():
    labels = ("012345678", "01r345A78", "01r3456A8", "01r34ZAq8")
    for idx, bn in enumerate((False, True)):
        for view, label in zip(m.panel.VIEWS, labels, strict=True):
            label = label.translate(m.old.BENGALI) if bn else label
            base = dict(ref(label), latin_weight="Regular", bengali_weight="Bold", group=str(idx),
                        view=view, script="bengali" if bn else "ascii")
            for face, bengali in m.panel.faces(base, label):
                for mode in m.panel.WIDTHS:
                    yield dict(base, face=face, bengali_face=bengali, width_mode=mode,
                               natural_width=260 if mode == "natural" else 169)


class Pairing(unittest.TestCase):
    def test_active_faces_and_natural_counterparts(self):
        refs = list(examples())
        scopes, pairs, joint = m.layout(refs)
        self.assertEqual(len(scopes["natural/number"]), 6)
        self.assertEqual(len(scopes["natural/number/latin_weight/Regular"]), 4)
        self.assertEqual(len(scopes["natural/number/bengali_weight/Bold"]), 2)
        self.assertEqual(len(scopes["condensed/multi/source_width/above"]), 36)
        self.assertEqual(len(pairs["natural/multi/Lato-NotoSans"]), 9)
        self.assertEqual(len(pairs["natural/adjacent-remote/bengali"]), 8)
        self.assertEqual(len(scopes["natural/multi/leading_script/ascii"]), 12)
        self.assertEqual(len(pairs["natural/number/NotoSerifBengali-NotoSansBengali"]), 1)
        self.assertEqual(len(joint["natural"]), 12)
        with self.assertRaisesRegex(ValueError, "Repeated"):
            m.layout(refs+refs[:1])

    def test_joint_and_matched_contrasts(self):
        refs = list(examples())
        x = {arm: np.ones((len(refs), 3, len(m.FEATURES)), dtype=np.int16) for arm in m.ARMS}
        j = next(i for i, r in enumerate(refs) if r["view"] == "adjacent" and r["face"] == "Lato-Regular"
                 and r["width_mode"] == "natural" and not r["bengali_face"])
        x["diverse"][j, 1, m.EXACT] = 0
        result = m.aggregate(refs, x)
        encoded = json.dumps(result, allow_nan=False)
        self.assertNotIn(refs[j]["label"], encoded)
        main = result["scopes"][m.PRIMARY]
        self.assertEqual((main["exact"]["lost"], main["focal"]["lost"], main["exact"]["n"]), (1, 0, 108))
        self.assertEqual(main["seeds"][1218]["lost"], 1)
        self.assertEqual(result["joint"]["natural"]["lost"], 1)
        self.assertEqual(result["joint"]["condensed"]["lost"], 0)
        within = result["within"]
        self.assertEqual(within["multi/condensed-natural"]["diverse"]["exact"]["gained"], 1)
        self.assertEqual(within["natural/adjacent-remote"]["diverse"]["exact"]["lost"], 1)
        self.assertEqual(within["natural/multi/Lato-NotoSans"]["diverse"]["exact"]["lost"], 1)


if __name__ == "__main__":
    unittest.main()
