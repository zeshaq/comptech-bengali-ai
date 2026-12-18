"""Synthetic-only tests of retention outcomes and paired group resampling."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import retention_metrics as metrics
else:
    import retention_metrics as metrics

ev = metrics.ev


def ref(key, *strings):
    ident = ev.digest(key.encode())
    words = [dict(text=t, box=[i*12, 0, i*12+10, 10]) for i, t in enumerate(strings)]
    return dict(id=ident, image_sha256=ident, img=ident+".png", height=10, width=96,
                blank=not words, words=words, label=" ".join(strings))


def answer(row):
    return [dict(w, box=w["box"].copy(), score=.95) for w in row["words"]]


def output(row):
    return dict({k: row[k] for k in ev.IDENTITY}, words=answer(row))


def write(path, rows):
    path.write_bytes(b"".join(ev.encode(x) for x in rows))
    return path


def probe_fixture():
    spellings = {"ordinary": ("fo", "fa"), "lookalike": ("aI", "aL"),
                 "substitution": ("2I8", "2L8", "218", "2১8"),
                 "number": ("003", "০০৩", "০0৩", "0০3")}
    records = []
    for kind, forms in spellings.items():
        for group in ("y", "x"):
            for view, text in zip(metrics.VIEWS[kind], forms, strict=True):
                slots = [0, 2] if kind == "number" else [1]
                records.append(dict(ref(group+kind+view, text), kind=kind, view=view, group=group,
                                    switches=slots, index=slots[0]))
    return records[::-1]


class OrdinaryTests(unittest.TestCase):
    def test_parent_correct_cohort_ignores_offsetting_gains(self):
        row = ref("line", "Al", "Al", "Bi", "০9-", "কল")
        before = answer(row)
        before[2]["text"] = "Bin"
        _, parent = metrics.ordinary([row], [before])
        after = answer(row)
        after[1]["text"] = "A১"
        after[3]["text"] = "09"
        counts, events = metrics.ordinary([row], [after], parent)
        self.assertEqual([counts[k] for k in ("latin", "latin_exact", "parent_latin", "retained",
                                             "lost", "lost_to_digit", "lost_one_letter_to_digit",
                                             "lost_to_bengali_digit")], [3, 2, 2, 1, 1, 1, 1, 1])
        self.assertEqual(events["retained"].tolist(), [True, False])
        self.assertEqual((counts["digit_value"], counts["digit_exact"]), (1, 0))
        self.assertEqual((counts["non_latin_exact"], counts["line_exact"]), (1, 0))

    def test_no_text_matching_and_no_line_credit_for_extras_or_wrong_order(self):
        row = ref("mixed", "A", "বি")
        words = answer(row)
        words[0]["box"][2] = 5
        counts, _ = metrics.ordinary([row], [words[::-1]])
        self.assertEqual((counts["word_exact"], counts["line_exact"]), (2, 0))
        words[0]["box"][2] = 4
        counts, _ = metrics.ordinary([row], [words])
        self.assertEqual((counts["word_exact"], counts["latin_exact"]), (1, 0))
        words = answer(row)
        counts, _ = metrics.ordinary([row], [words + words[:1]])
        self.assertEqual((counts["word_exact"], counts["line_exact"], counts["positive_extras"]), (2, 0, 1))
        words[0]["box"], words[1]["box"] = words[1]["box"], words[0]["box"]
        self.assertEqual(metrics.ordinary([row], [words])[0]["word_exact"], 0)

    def test_nfc_and_blank_false_read(self):
        row, blank = ref("word", "কো"), ref("blank")
        predicted = [dict(answer(row)[0], text="ক\u09c7\u09be")]
        counts, _ = metrics.ordinary([row, blank], [predicted, answer(ref("other", "1"))])
        self.assertEqual([counts[k] for k in ("line_exact", "blank_read", "blank_digits")], [1, 1, 1])


class ProbeTests(unittest.TestCase):
    def observe(self, target, prediction, kind="number", switches=(0, 2), width=10):
        row = dict(ref("target", target), kind=kind, switches=switches, index=switches[0])
        words = [] if prediction is None else [dict(text=prediction, box=[0, 0, width, 10], score=1)]
        return metrics.field_events(row, words)

    def test_digit_value_never_strips_letters_or_loses_leading_zeroes(self):
        result = self.observe("০1২", "012")
        self.assertTrue(result["value"] and result["script_only"])
        self.assertFalse(result["exact"] or result["position"])
        for error in ("০1২x", "০-1২", "1২"):
            observation = self.observe("০1২", error)
            self.assertFalse(observation["value"] or observation["position"])
        self.assertTrue(self.observe("০1২", "০1২x")["latin_intrusion"])
        self.assertTrue(self.observe("০1২", "০12")["position"])
        self.assertFalse(self.observe("০1২", "০12")["all_switches"])
        self.assertTrue(self.observe("০1২", "O1২")["digit_to_letter"])

    def test_length_and_omissions_count_against_position(self):
        for text in (None, "", "০", "০১2x"):
            result = self.observe("০১2", text)
            self.assertFalse(result["position"] or result["exact"])
            self.assertTrue(result["wrong_length"])
            self.assertEqual(result["missing"], not text)
        self.assertTrue(self.observe("০১2", "")["empty"])
        self.assertTrue(self.observe("০১2", None)["no_box"])
        self.assertTrue(self.observe("০১2", "০১2", width=5)["exact"])
        self.assertTrue(self.observe("০১2", "০১2", width=4)["misplaced"])

    def test_literal_letter_slot_and_digit_intrusion(self):
        data = self.observe("2I8", "218", "substitution", [1])
        self.assertTrue(data["letter_to_digit"])
        self.assertFalse(data["numeric"] or data["value"] or data["digit_intrusion"])
        data = self.observe("aI", "a১", "lookalike", [1])
        self.assertTrue(data["digit_intrusion"] and data["bengali_intrusion"])

    def test_group_membership_and_order(self):
        rows = probe_fixture()
        with patch.object(metrics, "GROUPS", 2):
            groups = metrics.probe_groups(rows)
            with self.assertRaises(ValueError):
                metrics.probe_groups(rows[:-1])
            with self.assertRaises(ValueError):
                metrics.probe_groups(rows + rows[:1])
        words = list(map(answer, rows))
        words[groups["number"][0, 2]] = []
        scores, arrays = metrics.probe_scores(rows, words, groups)
        mixed = scores["number"]["mixed"]
        self.assertEqual([mixed[k] for k in ("n", "exact", "missing", "position", "value")], [4, 3, 1, 3, 3])
        self.assertEqual(scores["number"]["complete"], 1)
        self.assertEqual(scores["number"]["by_position"], {"0": {"n": 8, "position": 7}})
        self.assertEqual(scores["number"]["views"]["ascii_mixed"]["exact"], 1)
        self.assertEqual(scores["substitution"]["all"]["numeric"], 4)
        self.assertEqual(arrays["mixed"]["exact"].tolist(), [[False, True], [True, True]])


class PairedTests(unittest.TestCase):
    def test_whole_groups_and_seed_means(self):
        # Opposite changes by group, with each changed group contributing two views.
        first = np.array([[True, True], [False, False]])
        second = ~first
        draws = np.array([[0, 0], [1, 1]])
        paired = metrics.paired([first]*3, [second, first, first], draws)
        self.assertEqual((paired["n"], paired["added"], paired["lost"]), (4, [2, 0, 0], [2, 0, 0]))
        self.assertEqual(paired["mean_pp"], 0)
        np.testing.assert_allclose(paired["paired_95_pp"], [-95/3, 95/3])
        with self.assertRaises(ValueError):
            metrics.paired([first], [second], draws)

    def test_reject_mismatched_rows_scores_and_regions(self):
        refs = [ref("left", "a"), ref("right", "b")]
        rows = list(map(output, refs))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows"
            boxes = metrics.predictions(refs, write(path, rows), None, True)[1]
            split = dict(rows[0], words=rows[0]["words"]*2)
            bad = dict(rows[0], words=[dict(rows[0]["words"][0], score=1.1)])
            for invalid in (rows[::-1], rows[:-1], rows*2, [split, rows[1]], [bad, rows[1]]):
                with self.assertRaises(ValueError):
                    metrics.predictions(refs, write(path, invalid), None, True)
            rows[0]["words"][0]["box"][2] -= 1
            with self.assertRaises(ValueError):
                metrics.predictions(refs, write(path, rows), boxes, True)

    def test_api_counts_seeds_comparisons_and_private_output(self):
        dev = [ref("first", "Ai", "০7"), ref("second")]
        probe = probe_fixture()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            d = write(folder / "dev", dev)
            p = write(folder / "probe", probe)

            def panel(refs, name):
                good = write(folder / name, map(output, refs))
                return dict(parent=good, **{a: dict.fromkeys(metrics.SEEDS, good) for a in metrics.ARMS})

            lines, fields = panel(dev, "lines"), panel(probe, "fields")
            old = {"mixed": lines["control"].copy()}
            damaged = list(map(output, dev))
            damaged[0]["words"][0]["text"] = "A1"
            lines["control"][1217] = write(folder / "old", damaged)
            damaged = list(map(output, probe))
            for row, item in zip(damaged, probe, strict=True):
                if item["view"] == "ascii_mixed":
                    row["words"][0]["text"] = "003"
            fields["control"][1218] = write(folder / "probe2", damaged)
            with (patch.object(metrics, "GROUPS", 2), patch.object(metrics, "DEV", ev.digest(d.read_bytes())),
                  patch.object(metrics, "PROBE", ev.digest(p.read_bytes()))):
                result = metrics.score(d, p, lines, fields, old)
                del old["mixed"][1218]
                with self.assertRaises(ValueError):
                    metrics.score(d, p, lines, fields, old)
            with self.assertRaises(ValueError):
                metrics.references(d, metrics.DEV)
        self.assertEqual(result["dev"]["runs"]["control"]["1217"]["lost_to_digit"], 1)
        ordinary = result["dev"]["comparisons"]
        self.assertEqual(ordinary["control_minus_mixed"]["retained"]["lost"], [1, 0, 0])
        self.assertEqual(ordinary["latin_minus_control"]["retained"]["added"], [1, 0, 0])
        comparison = result["probe"]["comparisons"]["both_minus_control"]
        self.assertEqual(comparison["number"]["complete"]["added"], [0, 2, 0])
        self.assertEqual(comparison["mixed"]["exact"]["added"], [0, 2, 0])
        self.assertEqual(comparison["mixed"]["value"]["added"], [0, 0, 0])
        np.testing.assert_allclose(comparison["mixed"]["exact"]["paired_95_pp"], [100/6, 100/6])
        serialized = json.dumps(result, allow_nan=False)
        for private in (str(folder), dev[0]["id"], probe[0]["id"], "A1", "Ai"):
            self.assertNotIn(private, serialized)


if __name__ == "__main__":
    unittest.main()
