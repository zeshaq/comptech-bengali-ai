"""In-memory, invented Grid 62 polygons only. No staged or model data."""
from copy import deepcopy
import json
from random import Random
from statistics import quantiles
import unittest

import grid69_metrics as study
from test_grid62_metrics import change, observation, source


def sample():
    pages = []
    for i in range(32):
        for view in study.frozen.VIEWS:
            page = source(view, i, ("blank", "ruled", "columns", "detached")[i % 4])
            routes, lines = {}, {}
            for name in study.frozen.METHODS:
                routes[name], lines[name] = observation(page, name)
            pages.append(dict(page=page, routes=routes, lines=lines))
    # The labels and geometry are shared. Only replace the lines being changed.
    runs = {tag: list(pages) for tag in reversed(study.TAGS)}

    def swap(tag, group, views, edits):
        for view in views:
            i = 6*group + study.frozen.VIEWS.index(view)
            row = pages[i]
            crop_lines = deepcopy(row["lines"]["closed"])
            first = int(row["page"]["surrounded"])
            for offset, word, text in edits:
                change(crop_lines[first+offset], word, text)
            runs[tag][i] = dict(row, lines=dict(row["lines"], closed=crop_lines))

    for seed in study.SEEDS:
        swap(f"numbers42-homogeneous-{seed}", 0, study.VIEWS, [(0, 1, "09"), (4, 1, "09")])
    swap("numbers42-mixed-1217", 1, study.VIEWS, [(2, 1, "L7ke")])
    swap("numbers42-mixed-1218", 2, ["tilt"], [(0, 1, "9")])
    return runs


class Paired(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = sample()
        cls.result = study.score(cls.inputs)
        cls.comparisons = cls.result["comparisons"]
        cls.main = cls.comparisons["mixed_minus_homogeneous"]

    def test_source_resampling_includes_all_seeds(self):
        pooled = self.main["pooled"]
        self.assertEqual((pooled["n"], pooled["before"], pooled["after"]), (384, 372, 379))
        self.assertEqual((pooled["gained"], pooled["lost"]), (12, 5))
        self.assertAlmostEqual(pooled["delta_pp"], 100*7/384)
        source_counts = pooled["sources"]
        self.assertEqual((source_counts["improved"], source_counts["declined"], source_counts["tied"]),
                         (1, 2, 29))
        self.assertEqual(source_counts["after_hist"], {"12": 30, "8": 1, "11": 1})
        self.assertEqual(source_counts["all_pass"]["before"], 31)
        self.assertEqual(source_counts["all_pass"]["after"], 30)
        self.assertEqual(pooled["views"]["tilt"]["lost"], 2)
        rng = Random(6901)
        keys = sorted(f"private-{i}" for i in range(32))
        values = {"private-0": 12, "private-1": -4, "private-2": -1}
        sims = [sum(values.get(keys[int(rng.random()*32)], 0) for _ in range(32))*100/384
                for _ in range(5000)]
        qq = quantiles(sims, n=40, method="inclusive")
        for a, b in zip(pooled["paired_95_pp"], (qq[0], qq[-1]), strict=True):
            self.assertAlmostEqual(a, b)
        for s, loss in zip(study.SEEDS, (4, 1, 0), strict=True):
            result = self.main["seeds"][str(s)]
            self.assertEqual((result["n"], result["gained"], result["lost"]), (128, 4, loss))

    def test_script_value_and_intrusion_transitions(self):
        closed = self.main["pooled"]["by_route"]["closed"]["tables"]
        for key, wins, losses in (
                ("ordinary_literal", 0, 4), ("latin_label_literal", 0, 4),
                ("unexpected_digit_words", 4, 0), ("numeric_literal", 24, 1),
                ("mixed_literal", 24, 1), ("digit_value", 0, 1),
                ("first_zero_literal", 24, 1), ("first_zero_value", 0, 1),
                ("first_zero_script_changed", 0, 24),
                ("dropped_zero", 1, 0), ("repeated_both_right", 12, 1),
                ("repeated_wrong_agreement", 0, 12)):
            self.assertEqual((closed[key]["gained"], closed[key]["lost"]), (wins, losses), key)
        self.assertEqual(closed["numeric_transitions"],
                         {"script_only_to_exact": 24, "exact_to_changed_value": 1,
                          "exact_to_exact": 4*384-25})
        totals = self.result["runs"]["numbers42-homogeneous-1217"]["closed"]["tables"]
        self.assertEqual(totals["repeated"]["agreed"], 128)
        self.assertEqual(totals["repeated"]["wrong_agreement"], 4)
        self.assertEqual(totals["leading"]["first_script_changed"], 8)
        self.assertEqual(totals["leading"]["first_value"], 256)
        self.assertEqual(totals["digits"]["digit_script_only"], 8)

    def test_secondary_directions_and_private_output(self):
        for comparison, gained, lost in (("latin_minus_mixed", 5, 0), ("mixed_minus_parent", 0, 5),
                                         ("latin_minus_parent", 0, 0)):
            pair = self.comparisons[comparison]["pooled"]
            self.assertEqual((pair["gained"], pair["lost"]), (gained, lost))
        control = self.result["runs"][study.PARENT]["v5"]["controls"]
        self.assertEqual(control["activity"]["pages"], 64)
        self.assertEqual(control["activity"]["blank_clean"], 16)
        self.assertEqual(control["joint"]["ordered_complete"], 48)
        encoded = json.dumps(self.result, allow_nan=False, ensure_ascii=False)
        for sentinel in ("private-", "L7ke", "শহর", "id-4-"):
            self.assertNotIn(sentinel, encoded)

    def test_reject_unpaired_inputs(self):
        tag = "keep48-latin-1219"
        runs = dict(self.inputs)
        del runs[tag]
        with self.assertRaises(ValueError):
            study.score(runs)
        runs[tag] = self.inputs[tag][:-1]
        with self.assertRaises(ValueError):
            study.score(runs)
        for error in ("page", "route", "region", "word"):
            rows = runs[tag] = list(self.inputs[tag])
            head = rows[0] = deepcopy(rows[0])
            if error == "page":
                head["page"]["id"] += "x"
            elif error == "route":
                head["routes"]["v5"]["crops"][0]["id"] += "x"
            elif error == "region":
                head["lines"]["v5"].pop()
            else:
                head["lines"]["v5"][0]["words"][0]["quad"][0][0] += 1
            with self.assertRaises(ValueError, msg=error):
                study.score(runs)


class Diagnostics(unittest.TestCase):
    def test_two_missing_or_empty_never_agree(self):
        page = source()
        route, lines = observation(page)
        for i in (0, 4):
            change(lines[i], 1, "")
        for observed in ([], lines):
            _, data, _, states = next(study._evaluate(page, route, "closed", {study.PARENT: observed}))
            repeat = data["repeated"]
            self.assertEqual((repeat["both_wrong"], repeat["both_nonempty"], repeat["agreed"]), (1, 0, 0))
            self.assertEqual(repeat["both_located"], int(bool(observed)))
            self.assertEqual(data["leading"]["no_digits"], 2)
            self.assertEqual(states[1], "empty" if observed else "unlocated")

    def test_unmatched_wrapper_and_blank_emission(self):
        page = source()
        route, lines = observation(page)
        change(lines[0], 1, "Y০9")
        _, data, hits, states = next(study._evaluate(page, route, "closed", {study.PARENT: lines}))
        self.assertEqual(data["digits"]["digit_exact_with_other_text"], 1)
        self.assertEqual(states[1], "other_text")
        self.assertEqual(len(hits["mixed_literal"][1]), 1)
        self.assertEqual(len(hits["digit_exact"][1]), 4)
        shell = source("control", control="blank")
        _, data, hits, states = next(study._evaluate(shell, route, "closed", {study.PARENT: lines}))
        self.assertFalse(states)
        self.assertEqual(data["activity"]["blank_text"], 1)
        self.assertEqual(data["activity"]["false_declaration"], 1)
        self.assertEqual(data["joint"]["ordered_complete"], 0)
        self.assertEqual(hits["blank_text"], ({0}, {0}))
