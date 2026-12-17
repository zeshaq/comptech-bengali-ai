"""Synthetic-only tests for the matched development shape analysis."""
from collections import Counter, defaultdict
from decimal import Decimal
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import alpha_shape_analysis as a
else:
    import alpha_shape_analysis as a


def ref(text, view="number"):
    return dict(label=text, group="unreported-group", kind="code", view=view, face="Lato-Regular",
                size=23, ink=24, script="alternating")


def word(text):
    return dict(text=text, box=[0, 0, 80, 28], score=Decimal(".99"))


class Analysis(unittest.TestCase):
    def test_differing_length_is_not_a_substitution(self):
        result = a.opportunity("88", "৪", 0)
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["different_length"], 1)
        self.assertEqual(result["aligned"], 0)
        self.assertEqual(result["crossed"], 0)
        self.assertEqual(a.outcome("88", "৪"), "length")

    def test_value_and_script_are_independent(self):
        same = a.opportunity("8", "৮", 0)
        self.assertEqual((same["crossed"], same["changed_value"], same["focal"]), (1, 0, 0))
        wrong = a.opportunity("8", "৪", 0)
        self.assertEqual((wrong["crossed"], wrong["changed_value"], wrong["isolated_focal"]), (1, 1, 1))
        self.assertEqual(a.opportunity("8", "7", 0)["same_script_wrong"], 1)
        self.assertEqual(a.opportunity("8", "B", 0)["letter_output"], 1)
        self.assertEqual(a.opportunity("৮8", "0৪", 1)["isolated_focal"], 0)

    def test_neighbors_use_reference_only(self):
        self.assertEqual(a.neighbors("38৪", 1), ("left/ascii3", "right/bengali4",
                                                   "context/ascii-bengali", "repeated/no"))
        self.assertIn("repeated/yes", a.neighbors("88A", 0))
        self.assertIn("context/edge-letter", a.neighbors("8S", 0))
        self.assertIn("context/bengali-edge", a.neighbors("৭8", 1))

    def test_score_and_source_denominators(self):
        arm = a.Arm()
        for seed in (1, 2, 3):
            arm.add(ref("88"), word("৪৪"), seed)
            arm.add(ref("8Q", "one"), word("৪Q"), seed)
        result = arm.result()
        self.assertEqual(result["persistence"]["fields_by_affected_seeds"][3], 2)
        self.assertEqual(result["fields"]["all"]["high_crossed"], 6)
        self.assertEqual(result["field_scores"]["all/ascii8"]["ctc"]["n"], 6)
        detail = result["focal"]["ascii8/all"]
        self.assertEqual((detail["aligned"], detail["focal"], detail["isolated_focal"]), (9, 9, 3))
        self.assertEqual((detail["source_positions"], detail["affected_positions"], detail["affected_sources"]),
                         (2, 2, 1))
        serialized = json.dumps(result, sort_keys=True)
        self.assertNotIn("unreported-group", serialized)
        self.assertEqual(serialized, json.dumps(arm.result(), sort_keys=True))

    def test_paired_alignment_and_numeric_regression(self):
        wrong_len = a.paired_events("85", "৪", "৪5")
        self.assertEqual(wrong_len["length_to_script"], 1)
        self.assertEqual(wrong_len["both_equal"], 0)
        self.assertEqual(wrong_len["crossed_new"], 0)
        changed = a.paired_events("8৪", "৪৪", "88")
        self.assertEqual((changed["script_to_script"], changed["ascii8_resolved"],
                          changed["bengali4_new"]), (1, 1, 1))
        self.assertEqual(changed["crossed_both"], 0)
        self.assertEqual(a.paired_events("84", "84", "B")["lost_to_length_with_letter"], 1)
        self.assertEqual(a.paired_events("8A", "8A", "84")["lost_to_letter"], 0)

    def test_adjacent_edit_keeps_only_unchanged_slots(self):
        source = dict(number=ref("8180"), one=ref("8A80"), two=ref("XA80"), four=ref("ZAPQ"))
        outputs = {k: word(v) for k, v in zip(source, ("8180", "৪A80", "XA4", "ZAPQ"))}
        table = defaultdict(Counter)
        a.adjacent_effect(source, outputs, table)
        self.assertEqual(table["ascii8/one/adjacent"], Counter(total=2, both_aligned=2, new=1))
        self.assertEqual(table["ascii8/two/adjacent"], Counter(total=1))
        self.assertEqual(table["ascii8/all/adjacent"]["total"], 3)

    def test_actual_glyph_and_resize(self):
        self.assertEqual(a.face_for("ascii8", "Lato-Bold"), "Lato-Bold")
        self.assertEqual(a.face_for("bengali4", "Lato-Bold"), "NotoSansBengali-Bold")
        self.assertEqual(a.face_for("bengali4", "LiberationSerif-Regular"), "NotoSerifBengali-Regular")
        self.assertEqual(a.width([10, 0, 259, 28]), (249, 248, 64))
        self.assertEqual(a.width([10, 0, 258, 28]), (248, 248, 64))
        self.assertEqual(a.width([10, 0, 18, 28]), (8, 16, 6))

    def test_column_run_coverage_is_explicit(self):
        pixels = np.full((15, 24), 237, np.uint8)
        pixels[2:12, 1:6] = pixels[3:11, 11:19] = 22
        first = dict(ref("8৪"), **{k: None for k in a.ink.KEYS})
        second = dict(first, label="8৪3")
        with patch.object(a.ink, "load_image", return_value=pixels):
            result = a.morphology(Path("."), [first, second], [dict(box=[1, 2, 19, 12])]*2)
        self.assertEqual(result["coverage"]["all"], Counter(n=2, covered=1))
        self.assertEqual(result["projected"]["Lato-Regular/ascii8"]["aspect"]["median"], .5)
        self.assertEqual(result["projected"]["Lato-Regular/bengali4"]["aspect"]["n"], 1)

    def test_pinned_aggregate_required_before_any_predictions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"scores").mkdir()
            (root/"scores"/"alpha54.json").write_bytes(b"{}")
            self.assertRaisesRegex(ValueError, "Expected frozen", a.load, root)


if __name__ == "__main__":
    unittest.main()
