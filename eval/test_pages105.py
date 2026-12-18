"""Checks for the harder Pages 105 tokens, their labels and the per-label accounting."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import unittest

import pages104 as base
import pages105 as p
import reader_formats as formats

REPO = Path.home() / "comptech-document-reader"
CENSUS = dict(single=161, switch_in_run=103, switch_at_mark=48, one_letter=48, letters=48)


def flat(spec):
    return [w for row in spec["rows"] for part in row["cells"] for w in part["words"]]


def switches(text):
    scripts = ["bn" if c in p.BN else "en" if c in p.EN else None for c in text]
    return [(a, b) for a, b in zip(scripts, scripts[1:]) if a and b and a != b]


class Tokens(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        formats.preflight()
        cls.old = [base.design(i) for i in range(p.PAGES)]
        cls.new = [p.design(i) for i in range(p.PAGES)]

    def test_roles_and_labels_follow_the_text_alone(self):
        roles = {"05218": "id", "০৫২১৮৪৭৩": "id", "5218": "code", "৯৪১৮০৩": "code", "12/03/2024": "date",
                 "১,২৫০.৫০": "amount", "12,400": "amount", "45-0721": "punctuated", "৩১৮/২২০৭": "punctuated"}
        self.assertEqual({t: p.role(t) for t in roles}, roles)
        for bad in ("5A18", "123", "12/3/2024", "1,25", "Branch"):
            with self.assertRaises(ValueError):
                p.role(bad)
        labels = {"০৭৫৯৯২৪": "single", "12/04/2022": "single", "০৮493": "switch_in_run", "69,1৮২": "switch_in_run",
                  "২৬৪-0221": "switch_at_mark", "581/১২৩৫": "switch_at_mark", "33R561": "one_letter",
                  "5MF5P5": "letters", "Branch:": None, "শাখা": None}
        self.assertEqual({t: p.label(t) for t in labels}, labels)

    def test_only_numeric_tokens_change_and_every_page_keeps_its_shape(self):
        census = Counter()
        for old, new in zip(self.old, self.new, strict=True):
            self.assertEqual(new, p.design(new["index"]))
            strip = lambda spec: [[(r["size"], r["baseline"], r["gap"], c["x"], c["align"], len(c["words"]))
                                   for c in r["cells"]] for r in spec["rows"]]
            self.assertEqual(strip(old), strip(new))
            self.assertEqual({k: old[k] for k in old if k != "rows"}, {k: new[k] for k in new if k != "rows"})
            before, after = flat(old), flat(new)
            self.assertEqual([x for x in before if not base.numeric(x)], [y for y in after if not base.numeric(y)])
            self.assertEqual([base.numeric(x) for x in before], [base.numeric(y) for y in after])
            numbers = [y for y in after if base.numeric(y)]
            self.assertEqual(len(numbers), len(set(numbers)))
            page = Counter(map(p.label, numbers))
            self.assertEqual((page["one_letter"], page["letters"], page["switch_at_mark"]), (1, 1, 1))
            self.assertGreaterEqual(min(page["single"], page["switch_in_run"]), 2)
            census.update(page)
        self.assertEqual(dict(census), CENSUS)

    def test_each_rule_changes_exactly_what_the_protocol_names(self):
        self.assertEqual(p.LETTERS, "ACEFHKMNPRTUWXY")
        seen = Counter()
        for old, new in zip(self.old, self.new, strict=True):
            for x, y in zip(flat(old), flat(new), strict=True):
                if not base.numeric(x):
                    continue
                kind, bengali, label = p.role(x), x[0] in p.BN, p.label(y)
                seen[kind, bengali, label] += 1
                if kind == "code":
                    letters = [c for c in y if c.isalpha()]
                    self.assertTrue(set(letters) <= set(p.LETTERS) and y.isascii() and len(y) == len(x))
                    self.assertTrue(all(b == a for a, b in zip(x.translate(p.TO_EN), y) if not b.isalpha()))
                    self.assertGreaterEqual(len(y) - len(letters), 2 if len(letters) > 1 else 3)
                    self.assertIn(len(letters), (1,) if label == "one_letter" else (2, 3))
                    continue
                self.assertEqual(x.translate(p.TO_EN), y.translate(p.TO_EN))
                if label == "single":
                    self.assertEqual(x, y)
                    self.assertIn((kind, bengali), (("id", True), ("amount", False), ("date", True), ("date", False)))
                elif label == "switch_in_run":
                    self.assertEqual(len(switches(y)), 1)
                    self.assertIn((kind, bengali), (("id", False), ("amount", True)))
                    self.assertIn(y[0], "0০" if kind == "id" else p.BN + p.EN)
                else:
                    self.assertEqual((label, kind, switches(y)), ("switch_at_mark", "punctuated", []))
                    left, right = y.replace("/", "-").split("-")
                    self.assertNotEqual(left[0] in p.BN, right[0] in p.BN)
        self.assertEqual({k[2] for k in seen}, set(p.LABELS))
        self.assertTrue(all(seen[k] >= 18 for k in seen), seen)

    def test_the_two_lettered_codes_stay_adjacent_in_one_cell(self):
        for new in self.new:
            pairs = [(a, b) for row in new["rows"] for part in row["cells"]
                     for a, b in zip(part["words"], part["words"][1:]) if p.label(a) == "one_letter"]
            self.assertEqual([p.label(b) for _, b in pairs], ["letters"])

    def test_pages_compose_and_differ_from_pages_104(self):
        rasters = set()
        for old, new in zip(self.old[:8], self.new[:8], strict=True):
            image, gold = base.compose(new)
            self.assertEqual([w["text"] for row in gold for w in row["words"]], flat(new))
            self.assertNotEqual(image.tobytes(), base.compose(old)[0].tobytes())
            rasters.add(image.tobytes())
        self.assertEqual(len(rasters), 8)
        for new in self.new[8:]:
            base.compose(new)


class Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        formats.preflight()
        cls.known = base.lexicon()
        cls.ledger, cls.refs = [], []
        for index in range(p.PAGES):
            spec = p.design(index)
            gold = base.compose(spec)[1]
            cls.refs.append(p.reference(spec, gold))
            cls.ledger += [dict(index=index, layout=spec["layout"], format=arm, gold=gold, error=None)
                           for arm in p.ARMS]

    def run_report(self, change=lambda emissions: None):
        emissions = [deepcopy(page["gold"]) for page in self.ledger]
        change(emissions)
        report = p.report(self.ledger, emissions, [False] * len(emissions), self.refs, self.known)
        text = json.dumps(report, sort_keys=True, allow_nan=False)
        self.assertNotIn("pages105-", text)
        self.assertNotIn("pages104-", text)
        return report

    def test_references_use_this_study_and_stay_unique(self):
        self.assertEqual([r["id"] for r in self.refs], [p.name(i) for i in range(p.PAGES)])
        self.assertEqual({r["id"] for r in self.refs}, {r["document"] for r in self.refs})
        self.assertEqual(sum(len(r["fields"]) for r in self.refs), 408)

    def test_exact_readings_fill_every_label_in_both_arms(self):
        report = self.run_report()
        for arm in p.ARMS:
            groups = report["tokens"]["groups"]
            self.assertEqual({k: (v["words"], v["exact"]) for k, v in groups[arm].items()},
                             {k: (n, n) for k, n in CENSUS.items()})
            for kind in p.LABELS:
                self.assertEqual(sum(groups[arm + "_" + x][kind]["words"] for x in p.LAYOUTS), CENSUS[kind])
            ledger = report["ledger"][arm]
            self.assertEqual((ledger["counts"]["exact_pages"], ledger["counts"]["silent_pages"],
                              ledger["numeric"]["fields"], ledger["numeric"]["raw_exact_fields"]), (48, 0, 408, 408))
            self.assertEqual(report["groups"][arm]["kinds"]["numeric_exact"], 408)
        self.assertEqual({k: (v["both"], v["lost"], v["gained"], v["neither"])
                          for k, v in report["tokens"]["jpeg_against_png"].items()},
                         {k: (n, 0, 0, 0) for k, n in CENSUS.items()})

    def test_each_kind_of_miss_is_charged_to_its_label_and_arm(self):
        def word(lines, kind, skip=0):
            return [(row, w) for row in lines for w in row["words"] if p.label(w["text"]) == kind][skip]

        def change(emissions):
            row, w = word(emissions[1], "switch_in_run")
            w["text"] = w["text"].translate(p.TO_EN)
            row, w = word(emissions[1], "one_letter")
            w["text"] = "".join("7" if c.isalpha() else c for c in w["text"])
            row, w = word(emissions[1], "switch_at_mark")
            row["words"].remove(w)
            row, w = word(emissions[0], "single")
            w["text"] += "1"
            for row in emissions[0] + emissions[1]:
                row["text"] = " ".join(w["text"] for w in row["words"])

        report = self.run_report(change)
        copy, original = report["tokens"]["groups"]["jpeg"], report["tokens"]["groups"]["png"]
        self.assertEqual((copy["switch_in_run"]["script_only"], copy["switch_in_run"]["exact"]), (1, 102))
        self.assertEqual((copy["one_letter"]["wrong"], copy["one_letter"]["exact"]), (1, 47))
        self.assertEqual((copy["switch_at_mark"]["unlocated"], copy["switch_at_mark"]["exact"]), (1, 47))
        self.assertEqual((copy["single"]["exact"], copy["letters"]["exact"]), (161, 48))
        self.assertEqual((original["single"]["wrong"], original["single"]["exact"]), (1, 160))
        paired = report["tokens"]["jpeg_against_png"]
        self.assertEqual([paired[k]["lost"] for k in ("switch_in_run", "one_letter", "switch_at_mark")], [1, 1, 1])
        self.assertEqual((paired["single"]["gained"], paired["single"]["lost"], paired["letters"]["lost"]), (1, 0, 0))
        for arm, pages_exact in (("png", 47), ("jpeg", 47)):
            self.assertEqual(report["ledger"][arm]["counts"]["exact_pages"], pages_exact)
            self.assertEqual(report["ledger"][arm]["counts"]["silent_pages"], 1)
        numeric = report["ledger"]["jpeg"]["numeric"]
        self.assertEqual((numeric["silent_fields"], numeric["raw_exact_fields"]), (3, 405))


@unittest.skipUnless((REPO / ".git").exists(), "needs the local Reader archive")
class Stage(unittest.TestCase):
    def test_both_arms_stage_every_line_and_rebuild_identically(self):
        nonces = ["%032x" % i for i in range(p.PAGES * len(p.ARMS))]
        with formats.pinned(REPO) as engine:
            files, ledger, docs, refs, meta = p.build(engine, nonces)
            again = p.build(engine, nonces)[0]
        self.assertEqual(files, again)
        self.assertEqual((len(ledger), len(refs), meta["errors"], meta["version"]), (96, 48, {}, "pages105-1"))
        for arm in p.ARMS:
            stats = meta["preparation"][arm]
            self.assertEqual((stats["pages"], stats["gold_lines"], stats["bands"], stats["complete"], stats["words"]),
                             (48, 540, 540, 48, 1889))
        self.assertEqual(meta["reference_words"], dict(CENSUS, lexicon=288, new=1193))
        self.assertEqual(meta["scripts"]["pages104.py"], p.PINS["pages104.py"])
        self.assertIn(b'"id":"pages105-00"', files["references.jsonl"])
        self.assertNotIn(b"pages104-", files["references.jsonl"])


if __name__ == "__main__":
    unittest.main()
