"""Invented bands, controls, decisions and bootstrap groups only."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import print_review81_metrics as review
else:
    import print_review81_metrics as review

study = review.study


def word(text, x=5, right=29):
    return dict(text=text, box=[x, 6, right, 20], score=1)


def band(gold, words, roles=None):
    ref = dict(words=gold, blank=not gold, roles=roles or ["code"]*len(gold),
               code_indices=[] if roles else list(range(len(gold))))
    delta = np.zeros((32, 208), dtype=bool)
    for w in gold:
        x, y, r, b = w["box"]
        delta[y:b, x:r] = True
    gaps = {(l["box"][2], r["box"][0]) for l, r in zip(words, words[1:])}
    shape = review.metric.geometry(ref, words, delta, gaps, gaps)
    reading = review.metric.reading(ref, words, shape)
    return review.band(ref, words, shape, reading)[0]


def choice(*failed):
    return {key: key not in failed for key in review.RULES}


class Accounting(unittest.TestCase):
    def test_digit_script_surround_and_leading_zero(self):
        target = [word("BX-০৩২")]
        for text, cause in (("BX-৩২", "wrong_value"), ("BX-032", "script_only"),
                            ("CX-০৩২", "wrong_surround"), ("BX032", "script_and_surround"),
                            ("", "wrong_value")):
            c = band(target, [word(text)], ["stock"])
            self.assertEqual(c["unflagged"], c["failed_fields"])
            self.assertEqual((c[cause], c["extra_claims"], sum(c[k] for k in review.FAILURES)), (1, 0, 1))
            self.assertEqual(c["dropped_zero"], int(text == "BX-৩২"))
        self.assertEqual(band([word("Å4")], [word("A\u030a4")], ["stock"])["correct_fields"], 1)

    def test_missing_blank_non_numeric_stock_and_extra_claim(self):
        missing = band([word("৫০")], [])
        self.assertEqual((missing["boundary"], missing["missing_fields"], missing["untouched_fields"]), (1, 1, 1))
        self.assertEqual(review.automatic(missing, True)["unflagged"], 1)
        extra = band([], [word("1")])
        self.assertEqual((extra["fields"], extra["extra_unmatched"], extra["unflagged"]), (0, 1, 1))
        c = band([word("BIN")], [word("B9N")], ["stock"])
        self.assertEqual((c["fields"], c["extra_nonnumeric"], c["wrong_ordinary"]), (0, 1, 1))
        self.assertEqual((c["unflagged"], c["extra_unmatched"]), (1, 0))

    def test_exact_text_on_split_and_unmatched_joined_claim(self):
        c = band([word("32", 5, 45)], [word("32", 5, 25), word("2", 29, 45)])
        self.assertEqual((c["correct_words"], c["located"], c["correct_fields"]), (1, 1, 0))
        self.assertEqual(c["correct_words_strict_fields"], 0)
        self.assertEqual((c["split_fields"], c["boundary"], c["extra_claims"], c["unflagged"]), (1, 1, 1, 2))
        pair = [word("31"), word("31", 36, 60)]
        merged = band(pair, [word("3131", 5, 60)])
        self.assertEqual((merged["joined_fields"], merged["failed_fields"], merged["extra_claims"]), (2, 2, 1))
        self.assertEqual(merged["unflagged"], 3)
        held = review.automatic(merged, False)
        self.assertEqual((held["fields"], held["referred_fields"], held["unflagged"]), (2, 2, 0))
        self.assertEqual((held["correct_words"], held["words"], held["referred_words"]), (0, 2, 2))

    def test_directional_decision_constraints(self):
        valid = [choice(), choice("joint"), choice("joint", "readers"),
                 choice("single", "readers", "boundaries", "joint")]
        review.validate(valid, 4)
        self.assertRaises(ValueError, review.validate, valid, 5)
        for item in (choice("all"), choice("single", "joint"), choice("readers"), choice("boundaries"),
                     dict(choice(), joint=1), dict(choice(), extra=True), {}, None):
            self.assertRaises(ValueError, review.validate, [item], 1)

    def test_exact_gates_and_zero_work(self):
        c = dict(fields=20, correct_fields=19, positive=10, positive_passed=9, failed_fields=0, extra_claims=0)
        self.assertTrue(review.gates(c)["advance"])
        for key, val in (("correct_fields", 18), ("positive_passed", 8), ("failed_fields", 1), ("extra_claims", 1)):
            self.assertFalse(review.gates({**c, key: val})["advance"])
        referred = review.gates(dict.fromkeys(c, 0))
        self.assertTrue(referred["zero_failures"] and referred["zero_extras"])
        self.assertFalse(referred["advance"])


def fixture(stock=True, fail=True):
    """A compact, artificial six-band panel with repeated halves and gross errors."""
    panel = study.panel.old
    cfg = dict(group="synthetic-ink", dimensions=(208, 32), paper="strong", ruled=stock,
               order=["target", "bn", "mixed", "en", "amount", "negative"])
    rows, pages, stream, images, bands, decisions = [], [], [], {}, {}, []
    for kind in cfg["order"]:
        views = panel.k.CODES if kind == "target" else ("negative",) if kind == "negative" else panel.k.VIEWS
        for view in views:
            key = kind+"-"+view
            item = dict(id=key, img=key+".png", image_sha256=key, width=208, height=32)
            terms, codes = [("heading", "Box"), ("item", "Tape"), ("modifier", "Red")], []
            if kind in ("target", "bn", "en"):
                terms.append(("compound", "Room"))
            if kind == "mixed" and stock:
                terms.append(("stock", "BX-04"))
            if kind == "amount":
                terms.append(("price", "1.70") if stock else ("number", "৩৬"))
            if kind == "target":
                codes = [1, 2] if view.endswith("two") else [1]
                terms[1:1] = [("code", "08" if len(codes) == 2 else "0808") for _ in codes]
            if kind == "negative":
                terms = []
            raw = [word(text, 5+32*j, 29+32*j) for j, (_, text) in enumerate(terms)]
            image, paper = panel.canvas(cfg, kind)
            for w in raw:
                image.paste(32, w["box"])
            ref = dict(item, words=raw, roles=[k for k, _ in terms], face="Sans", kind=kind, view=view,
                       code_indices=codes, pivot=2, blank=not raw, paper=paper, script="ascii", group=cfg["group"])
            bands[kind, view] = image, ref
            images[key] = np.asarray(image)
            guessed = deepcopy(raw)
            d = choice()
            if fail:
                if key == "bn-compact":
                    guessed[0]["text"] = "৪"
                    d = choice("boundaries", "joint")
                if key == "amount-compact":
                    guessed[-1]["text"] = "170"
                    d = choice("readers", "joint")
                if key == "target-compact_one":
                    guessed[1]["text"] = "০৮০৮"
                    d = choice("joint")
                if key == "target-compact_two":
                    guessed[1:3] = [word("0808", 37, 93)]
                    d = choice("single", "readers", "boundaries", "joint")
            rows.append((len(rows), ref, item))
            stream.append(json.dumps(dict(item, words=guessed)).encode())
            decisions.append(d)
    for sp in panel.k.VIEWS:
        for code in panel.k.CODES:
            pages.append(panel.page_map(cfg, bands, sp, code))
    return rows[::-1], pages, images, stream, decisions


def measured(rows, pages, images, stream, decisions):
    tables = review.Tables()
    review.validate(decisions, len(rows))
    with patch.object(study.ink, "load_image", side_effect=lambda _, item: images[item["id"]]):
        data = review.group(Path("."), rows, pages, stream, decisions, tables)
    return tables, data


class Aggregate(unittest.TestCase):
    def test_cross_check_every_original_table_and_scope(self):
        inputs = fixture()
        tables, _ = measured(*inputs)
        rows, pages, images, stream, _ = inputs
        streams = {a: {k: stream for k in study.SEEDS} for a in study.ARMS}
        changes = {a+"-"+b: study.metric.Tables() for a, b in study.PAIRS}
        with patch.object(study.ink, "load_image", side_effect=lambda _, item: images[item["id"]]):
            original = study.group(Path("."), rows, pages, streams, changes)["varied"]
        expected = dict(geometry=original["geometry"], readings=original["seeds"][1217])
        self.assertEqual(json.dumps(tables.baseline, sort_keys=True), json.dumps(expected, sort_keys=True))

    def test_nested_and_non_nested_transitions(self):
        tables, _ = measured(*fixture())
        methods = tables.methods
        a = methods["all"]["unique"]
        self.assertEqual((a["bands"], a["words"], a["fields"], a["correct_fields"]), (21, 86, 14, 10))
        self.assertEqual((a["boundary"], a["wrong_surround"], a["script_only"]), (2, 1, 1))
        self.assertEqual((a["unflagged"], a["wrong_ordinary"], a["extra_claims"]), (6, 1, 2))
        self.assertEqual(methods["all"]["placed"]["unflagged"], 24)
        self.assertEqual(methods["all"]["fields_by"]["role/stock"]["fields"], 4)
        self.assertEqual(methods["all"]["bands_by"]["target/halves/same"]["bands"], 4)
        self.assertEqual(methods["all"]["bands_by"]["target/shape/two"]["fields"], 4)
        self.assertEqual(methods["all"]["fields_by"]["leading/yes"]["fields"], 10)
        self.assertEqual(methods["all"]["bands_by"]["negative/rule"]["passed"], 1)
        j = methods["joint"]["unique"]
        self.assertEqual((j["referred"], j["correct_fields"], j["referred_fields"], j["unflagged"]), (4, 10, 4, 0))
        self.assertEqual((j["words"], j["correct_words"], j["referred_words"]), (86, 67, 19))
        self.assertEqual([m["pages"]["passed"] for m in methods.values()], [16, 12, 9, 9, 6])
        self.assertEqual([m["pages"]["correct_pages"] for m in methods.values()], [6]*5)
        self.assertEqual(methods["joint"]["placed"]["correct_words"], 268)
        self.assertLess(methods["joint"]["pages"]["correct_words"], 268)
        delta = tables.paired["joint-single"]["unique"]
        self.assertEqual((delta["unflagged_lost"], delta["passed_lost"], delta["correct_fields_lost"]), (3, 3, 0))
        opposite = tables.paired["boundaries-readers"]["unique"]
        self.assertEqual((opposite["unflagged_gained"], opposite["unflagged_lost"]), (1, 1))
        self.assertNotIn("synthetic-ink", json.dumps(methods, allow_nan=False))

    def test_negative_alone_can_refer_all_pages(self):
        rows, pages, images, stream, decisions = fixture(False, False)
        for j, ref, _ in rows:
            if ref["blank"]:
                decisions[j] = choice("joint")
        tables, _ = measured(rows, pages, images, stream, decisions)
        joint = tables.methods["joint"]
        self.assertEqual((joint["unique"]["referred"], joint["placed"]["referred"]), (1, 16))
        self.assertEqual(joint["pages"]["correct_pages"], 0)
        self.assertEqual(joint["pages"]["referred_words"], 328)
        self.assertEqual(joint["placed"]["correct_words"], 328)
        self.assertEqual(joint["fields_by"]["role/number"]["correct_fields"], 4)
        self.assertEqual(joint["bands_by"]["negative/plain"]["referred"], 1)
        self.assertTrue(review.gates(joint["unique"])["advance"])
        pages[0]["pixel_sha256"] = "0"*64
        self.assertRaises(ValueError, measured, rows, pages, images, stream, decisions)

    def test_pooled_intervals_on_sorted_shared_draws(self):
        groups = {"z": [1, 1, 1, 0, 0, 1], "a": [5, 3, 2, 3, 2, 6], "i": [7, 6, 5, 2, 1, 8]}
        data = {k: [v for _ in review.RATES] for k, v in groups.items()}
        result = review.estimate(data)
        rows = [groups[k] for k in sorted(groups)]
        draws = np.random.Generator(np.random.PCG64(8101)).choice(3, size=(5000, 3))
        for b, a in review.PAIRS:
            l, h = review.RULES.index(a), review.RULES.index(b)
            changes = [100*sum(rows[g][h]-rows[g][l] for g in draw)/sum(rows[g][-1] for g in draw)
                       for draw in draws]
            x = result[b+"-"+a]["correct_fields"]
            self.assertEqual(x["n"], 15)
            self.assertEqual(x["up"]+x["down"]+x["tied"], 3)
            self.assertEqual(x["interval_pp"], np.percentile(changes, [2.5, 97.5]).tolist())
        with self.assertRaises(ValueError):
            review.estimate({"z": [[0]*6 for _ in review.RATES]})

    def test_complete_arithmetic_with_no_automatic_outputs(self):
        rows, pages, images, stream, flags = fixture(False, False)
        flags[:] = [choice("joint")]*len(flags)
        tables, data = measured(rows, pages, images, stream, flags)
        c = tables.methods["joint"]["unique"]
        self.assertEqual((c["fields"], c["correct_fields"], c["referred_fields"]), (10, 0, 10))
        self.assertEqual((c["referred"], c["positive_passed"], c["correct_words"]), (21, 0, 0))
        point = review.estimate({"one": data}, draws=4)["joint-single"]
        self.assertEqual(point["correct_fields"]["delta_pp"], -100)
        self.assertEqual(point["referred"]["delta_pp"], 100)
        self.assertEqual(point["passed_pages"]["delta_pp"], -100)
        self.assertEqual(point["correct_pages"]["delta_pp"], -100)
        self.assertFalse(review.gates(c)["advance"])

    def test_reconcile_all_counts_and_paired_corruption(self):
        # Reuse the two tiny source types to exercise the full population arithmetic.
        def repeat(dest, source):
            for name, c in source.items():
                if isinstance(c, Counter):
                    dest[name].update({k: v*128 for k, v in c.items()})
                else:
                    repeat(dest[name], c)

        totals, data = review.Tables(), {}
        for variant in (False, True):
            tables, sample = measured(*fixture(variant, variant))
            repeat(vars(totals), vars(tables))
            for j in range(128):
                data[variant, j] = sample
        results = review.estimate(data)
        self.assertEqual(results["joint-single"]["correct_fields"]["n"], 3072)
        # Solid rectangles have no interior candidate gaps.
        with patch.object(study, "GAPS", 16384):
            review.reconcile(totals, results)
            totals.paired["joint-single"]["unique"]["failed_fields_lost"] -= 1
            self.assertRaisesRegex(ValueError, "Paired count", review.reconcile, totals, results)
            totals.paired["joint-single"]["unique"]["failed_fields_lost"] += 1
            totals.methods["all"]["fields_by"]["role/code"]["fields"] -= 1
            self.assertRaisesRegex(ValueError, "Numeric reference", review.reconcile, totals, results)


if __name__ == "__main__":
    unittest.main()
