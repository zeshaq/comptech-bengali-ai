"""Checks for the Pages 106 panel, its text-only referral rules and their accounting."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import unittest

import pages104 as base
import pages105 as harder
import pages106 as p
import reader_formats as formats

REPO = Path.home() / "comptech-document-reader"
CENSUS = dict(single=155, switch_in_run=109, switch_at_mark=48, one_letter=48, letters=48)


def flat(spec):
    return [w for row in spec["rows"] for part in row["cells"] for w in part["words"]]


class Rules(unittest.TestCase):
    def test_each_rule_gives_the_protocol_answer_for_a_text(self):
        cases = {  # text: (mixed, lookalike, lettered, odd_letter)
            "12345": (0, 0, 0, 0), "১২৩৪৫": (0, 0, 0, 0), "12/03/2024": (0, 0, 0, 0), "1,250.50": (0, 0, 0, 0),
            "১২345": (1, 0, 0, 0), "১২-345": (1, 0, 0, 0), "১০345": (1, 1, 0, 0), "১২845": (1, 1, 0, 0),
            "12৪৫৬": (1, 1, 0, 0), "0৬৬৮": (1, 1, 0, 0), "৩০-845": (1, 0, 0, 0), "4K718": (0, 0, 1, 0),
            "4k718": (0, 0, 1, 1), "53O8KN": (0, 0, 1, 1), "KB7184": (0, 0, 1, 0), "৪K৭": (0, 0, 1, 0),
            "Branch": (0, 0, 0, 0), "Order": (0, 0, 0, 0), "শাখা": (0, 0, 0, 0), "": (0, 0, 0, 0)}
        for text, expected in cases.items():
            got = tuple(int(bool(p.RULES[k](text))) for k in ("mixed", "lookalike", "lettered", "odd_letter"))
            self.assertEqual(got, expected, text)
            self.assertFalse(p.POLICIES["none"](text))
            self.assertEqual(bool(p.POLICIES["broad"](text)), bool(expected[0] or expected[2]), text)
            self.assertEqual(bool(p.POLICIES["narrow"](text)), bool(expected[1] or expected[3]), text)

    def test_a_rule_never_refers_a_word_without_a_digit(self):
        words = base.BN_WORDS + base.EN_WORDS + [w + ":" for w in base.EN_WORDS] + ["Oo", "o", "O", "-", "x"]
        for rule in (*p.RULES.values(), *p.POLICIES.values()):
            self.assertFalse(any(rule(w) for w in words))


class Panel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        formats.preflight()
        cls.specs = [p.design(i) for i in range(p.PAGES)]

    def test_new_draws_keep_the_layout_grid_and_the_token_rules(self):
        census = Counter()
        for index, spec in enumerate(self.specs):
            self.assertEqual(spec, p.design(index))
            old = base.design(index)
            self.assertEqual([spec[k] for k in ("index", "layout", "face", "weight", "draw")],
                             [old[k] for k in ("index", "layout", "face", "weight", "draw")])
            self.assertEqual(len(spec["rows"]), len(old["rows"]))
            numbers = [w for w in flat(spec) if base.numeric(w)]
            self.assertEqual(len(numbers), len(set(numbers)))
            page = Counter(map(p.label, numbers))
            self.assertEqual((page["one_letter"], page["letters"], page["switch_at_mark"]), (1, 1, 1))
            self.assertGreaterEqual(min(page["single"], page["switch_in_run"]), 2)
            pairs = [(a, b) for row in spec["rows"] for part in row["cells"]
                     for a, b in zip(part["words"], part["words"][1:]) if p.label(a) == "one_letter"]
            self.assertEqual([p.label(b) for _, b in pairs], ["letters"])
            self.assertTrue(all(set(w.rstrip(":")) <= set("".join(base.BN_WORDS + base.EN_WORDS))
                                for w in flat(spec) if not base.numeric(w)))
            census.update(page)
        self.assertEqual(dict(census), CENSUS)

    def test_no_page_repeats_an_earlier_panel(self):
        earlier, numbers = set(), set()
        for index in range(p.PAGES):
            for spec in (base.design(index), harder.design(index)):
                earlier.add(tuple(flat(spec)))
                numbers.update(w for w in flat(spec) if base.numeric(w))
        fresh = [w for spec in self.specs for w in flat(spec) if base.numeric(w)]
        self.assertFalse({tuple(flat(spec)) for spec in self.specs} & earlier)
        self.assertEqual((len(fresh), len(set(fresh)), len(set(fresh) & numbers)), (408, 408, 2))
        rasters = {base.compose(spec)[0].tobytes() for spec in self.specs}
        self.assertEqual(len(rasters), p.PAGES)
        self.assertFalse(rasters & {base.compose(harder.design(i))[0].tobytes() for i in range(0, p.PAGES, 6)})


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
        self.assertNotIn("pages106-", json.dumps(report, sort_keys=True, allow_nan=False))
        return report

    def test_exact_readings_cost_only_the_referred_correct_words(self):
        entries = self.run_report()["referral"]
        self.assertEqual(set(entries), {f"{arm}:{k}" for arm in p.ARMS for k in (*p.RULES, *p.POLICIES)})
        for arm in p.ARMS:
            for title, referred, pages_referred in (("none", 0, 0), ("broad", 253, 48), ("narrow", 44, 34)):
                entry = entries[arm + ":" + title]
                words, counts = entry["words"], entry["ledger"]["all"]["counts"]
                self.assertEqual((words["numeric"]["words"], words["numeric"].get("correct_referred", 0),
                                  words["numeric"]["correct_automatic"]), (408, referred, 408 - referred))
                self.assertEqual((words["ordinary"]["words"], words["ordinary"]["correct_automatic"]), (1503, 1503))
                self.assertEqual((counts["referred_pages"], counts["silent_pages"], counts["raw_exact_pages"],
                                  counts["exact_pages"], counts["withheld_predictions"]),
                                 (pages_referred, 0, 48, 48 - pages_referred, referred))
                self.assertEqual(sum(entry["ledger"][x]["counts"]["referred_pages"] for x in p.LAYOUTS), pages_referred)
                self.assertEqual(sum(words[k]["words"] for k in p.LABELS), 408)
            self.assertNotIn("ledger", entries[arm + ":mixed"])
            self.assertEqual([entries[arm + ":" + k]["words"]["numeric"].get("correct_referred", 0)
                              for k in ("mixed", "lookalike", "lettered", "odd_letter")], [157, 44, 96, 0])
            self.assertEqual(entries[arm + ":narrow"]["words"]["switch_in_run"]["correct_referred"], 44)

    def test_a_referred_error_is_covered_and_an_unreferred_one_stays_silent(self):
        def find(lines, test):
            return next((row, w) for row in lines for w in row["words"] if test(w["text"]))

        def change(emissions):
            seen = find(emissions[1], lambda t: p.label(t) == "switch_in_run" and not p.lookalike(t))[1]
            seen["text"] = "৪" + seen["text"][1:] if seen["text"][1] in base.EN else "8" + seen["text"][1:]
            self.assertTrue(p.lookalike(seen["text"]))
            hidden = find(emissions[3], lambda t: p.label(t) == "switch_in_run")[1]
            hidden["text"] = hidden["text"].translate(harder.TO_EN)
            cased = find(emissions[5], lambda t: p.label(t) == "one_letter")[1]
            cased["text"] = cased["text"].lower()
            plain = find(emissions[7], lambda t: p.label(t) == "single" and t.isdecimal())[1]
            digits = base.BN if plain["text"][-1] in base.BN else base.EN
            plain["text"] = plain["text"][:-1] + digits[(digits.index(plain["text"][-1]) + 1) % 10]
            for lines in emissions:
                for row in lines:
                    row["text"] = " ".join(w["text"] for w in row["words"])

        entries = self.run_report(change)["referral"]
        expected = dict(none=(0, 4, 4), broad=(2, 2, 2), narrow=(2, 2, 2))
        for title, (caught, missed, silent_pages) in expected.items():
            entry = entries["jpeg:" + title]
            words, counts = entry["words"]["numeric"], entry["ledger"]["all"]["counts"]
            self.assertEqual((words.get("wrong_referred", 0), words.get("wrong_automatic", 0)), (caught, missed), title)
            self.assertEqual((counts["silent_pages"], counts["raw_exact_pages"]), (silent_pages, 44), title)
            self.assertEqual(entry["ledger"]["all"]["numeric"]["silent_fields"], missed, title)
            self.assertEqual(entries["png:" + title]["words"]["numeric"].get("wrong_automatic", 0), 0)
        self.assertEqual(entries["jpeg:lookalike"]["words"]["numeric"]["wrong_referred"], 1)
        self.assertEqual(entries["jpeg:odd_letter"]["words"]["numeric"]["wrong_referred"], 1)
        self.assertEqual(entries["jpeg:broad"]["words"]["single"]["wrong_automatic"], 1)
        self.assertEqual(entries["jpeg:broad"]["words"]["switch_in_run"]["wrong_automatic"], 1)

    def test_an_extra_referred_word_is_counted_apart_from_the_references(self):
        def change(emissions):
            row = emissions[0][0]
            box = row["words"][-1]["box"]
            row["words"].append(dict(text="9০9", box=[box[2] + 40, box[1], box[2] + 90, box[3]]))

        entries = self.run_report(change)["referral"]
        self.assertEqual(dict(entries["png:broad"]["words"]["extra"]), dict(words=1, referred=1))
        self.assertEqual(dict(entries["png:none"]["words"]["extra"]), dict(words=1, referred=0))
        self.assertEqual(entries["jpeg:broad"]["words"]["extra"]["words"], 0)


@unittest.skipUnless((REPO / ".git").exists(), "needs the local Reader archive")
class Stage(unittest.TestCase):
    def test_both_arms_stage_every_line_and_rebuild_identically(self):
        nonces = ["%032x" % i for i in range(p.PAGES * len(p.ARMS))]
        with formats.pinned(REPO) as engine:
            files, ledger, docs, refs, meta = p.build(engine, nonces)
            again = p.build(engine, nonces)[0]
        self.assertEqual(files, again)
        self.assertEqual((len(ledger), len(refs), meta["errors"], meta["version"]), (96, 48, {}, "pages106-1"))
        for arm in p.ARMS:
            stats = meta["preparation"][arm]
            self.assertEqual((stats["pages"], stats["gold_lines"], stats["bands"], stats["complete"], stats["words"]),
                             (48, 540, 540, 48, 1911))
        self.assertEqual(meta["reference_words"], dict(CENSUS, lexicon=284, new=1219))
        self.assertEqual({k: meta["scripts"][k] for k in p.PINS}, p.PINS)
        self.assertIn(b'"id":"pages106-00"', files["references.jsonl"])
        self.assertNotIn(b"pages105-", files["references.jsonl"])


if __name__ == "__main__":
    unittest.main()
