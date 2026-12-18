"""Invented in-memory receipts only. No panel, files or model."""
from copy import deepcopy
from decimal import Decimal
from hashlib import sha256
from itertools import product
import json
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

if __package__:
    from . import print_amounts86_metrics as m
else:
    import print_amounts86_metrics as m

DIGITS = "০১২৩৪৫৬৭"
AMOUNT = "৳০,১২,৩৪৫.৬৭"
LEFT, RIGHT = (20, 10, 120, 40), (140, 10, 240, 40)
ONE = dict.fromkeys(m.COUNTS, 1)


def word(text=AMOUNT, box=LEFT, score="0.99"):
    return dict(text=text, box=list(box), score=Decimal(score))


def example(view="amount", capture="original", *, index=0):
    kind = "single" if view in m.SINGLE else view
    texts = dict(amount=[AMOUNT], digits=[DIGITS], code=["০১Ab২৩৪৫৬৭"], en=["Sunroof"], bn=["জলকল"],
                 pair=["০১২৩৪৫.৬৭", "১২৩৪৫৬৭৮.৯০"], blank=[])[view]
    words = [dict(text=x, box=list(b)) for x, b in zip(texts, (LEFT, RIGHT))]
    factors = dict.fromkeys(m.FACTORS)
    if kind != "blank":
        factors.update(face="Sans", size=17, contrast=96)
    if kind in ("single", "pair", "code"):
        factors.update(leading=True, length=10 if kind == "code" else 8, script="bengali", first="bengali",
                       format={"single": "grouped", "pair": "bare", "code": None}[kind])
    group = sha256(f"synthetic {kind} {index}".encode()).hexdigest()
    key = sha256((group+view+capture).encode()).hexdigest()
    return dict(factors, group=group, id=key, img=key+".png", image_sha256=key, width=512, height=80,
                view=view, kind=kind, capture=capture, words=words)


def references(counts=ONE):
    return sorted((example(v, capture, index=i) for k, n in counts.items() for i in range(n)
                   for v in (m.SINGLE if k == "single" else [k]) for capture in m.CAPTURES), key=lambda r: r["id"])


def streams(n):
    return {arm: {s: [[] for _ in range(n)] for s in m.SEEDS} for arm in m.ARMS}


class MetadataTests(unittest.TestCase):
    def test_blind_order_views_and_factors(self):
        rows = references()
        with patch.object(m, "COUNTS", ONE), patch.object(m, "_population"):
            self.assertEqual(len(m._groups(rows)), 6)
            a = next(i for i, r in enumerate(rows) if r["view"] == "amount")
            for change in [dict(leading=1), dict(length=10), dict(view="code"), dict(size=29), dict(contrast=182),
                           dict(group="0"*64), dict(words=[dict(text=AMOUNT, box=list(RIGHT))]),
                           dict(image_sha256="0"*64), dict(width=512.)]:
                changed = rows.copy()
                changed[a] = dict(rows[a], **change)
                with self.assertRaises(ValueError):
                    m._groups(changed)
            for invalid in (rows[1:], rows[::-1], [rows[1]] + rows[1:]):
                with self.assertRaises(ValueError):
                    m._groups(invalid)
            for view, bad in [("digits", DIGITS[::-1]), ("code", "০১২৩৪৫৬৭Ab"), ("en", "জলকল"),
                              ("pair", "০১২৩৪৫.০৬৭"), ("amount", "৳০১,২,৩৪৫.৬৭")]:
                changed = deepcopy(rows)
                for r in changed:
                    if r["view"] == view:
                        r["words"][0]["text"] = bad
                with self.assertRaises(ValueError):
                    m._groups(changed)

    def test_script_counts_only_digit_positions(self):
        for raw, text, pattern in [("০1২3৪5৬7", "৳০,1২,3৪5.৬7", "alternating"),
                                   ("০১২৩4567", "৳০,১২,৩45.67", "block")]:
            r = dict(example(), script=pattern, words=[dict(text=text, box=list(LEFT))])
            m._source(r, raw)
            with self.assertRaises(ValueError):
                m._source(dict(r, first="ascii"), raw)
            with self.assertRaises(ValueError):
                m._source(dict(r, leading=False), raw)
        with self.assertRaises(ValueError):
            m._number("০০১২৩৪.৫৬", 8, True, "bengali", "bengali", "bare")
        code = dict(example("code"), script="alternating", words=[dict(text="০1A২3b৪5৬7", box=list(LEFT))])
        m._source(code, None)

    def test_full_grid_and_balanced_first_script_in_each_cell(self):
        originals = [dict(kind=k) for k, n in m.COUNTS.items() if k != "single" for _ in range(n)]
        for cell in product(*m.DESIGN.values()):
            for n, zero in product((8, 10, 12), (False, True)):
                factors = dict(zip(m.DESIGN, cell))
                first = factors["script"]
                if first in ("alternating", "block"):
                    first = "ascii" if zero else "bengali"
                originals.append(dict(factors, kind="single", leading=zero, length=n, first=first))
        m._population(originals)
        for change in (dict(first="bengali"), dict(length=10), dict(contrast=96), dict(kind="code")):
            with self.assertRaises(ValueError):
                m._population([*originals[:-1], dict(originals[-1], **change)])

    def test_evidence_shape_and_exact_score_types(self):
        data = streams(1)
        data["digits"][1217][0] = [word()]
        m._streams(data, 1)
        for change in [dict(score=s) for s in (Decimal("NaN"), Decimal("0.98999999999999999999"),
                                               0.99, False, 2)] + [dict(extra=True), dict(box=[0, 0, 513, 2])]:
            data["digits"][1217][0] = [dict(word(), **change)]
            with self.assertRaises(ValueError):
                m._streams(data, 1)
        for key, stream in [(1217, []), (1217, [None]), ("1217", [[]]), (1217., [[]])]:
            bad = streams(1)
            bad["joint"].pop(1217)
            bad["joint"][key] = stream
            with self.assertRaises(ValueError):
                m._streams(bad, 1)
        with self.assertRaises(ValueError):
            m._streams(dict(streams(1), more={}), 1)


class OutcomeTests(unittest.TestCase):
    def test_marks_zeroes_and_scripts(self):
        for text, flags in [(AMOUNT, (1, 1, 1, 1, 0)), ("৳০,12,৩৪৫.৬৭", (0, 0, 1, 1, 0)),
                            ("৳০,১২,৩৪.৫৬৭", (0, 1, 1, 0, 0)), (AMOUNT[1:], (0, 1, 1, 0, 0)),
                            ("৳১২,৩৪৫.৬৭", (0, 0, 0, 0, 1)), ("", (0, 0, 0, 0, 0))]:
            c = m.measure(example(), [word(text)])
            self.assertEqual(tuple(c[k] for k in ("exact", "digit_exact", "digit_value",
                                                  "marks_exact", "dropped_zero")), flags)
        c = m.measure(example("code"), [word("০১AC২৩৪৫৬৭")])
        self.assertEqual((c["digit_exact"], c["exact"]), (1, 0))

    def test_geometry_failures_and_high_scores(self):
        for words, flags in [([], (0, 0, 0)), ([word(box=(20, 10, 70, 40))], (1, 0, 0)),
                             ([word(box=(20, 10, 69, 40))], (0, 1, 1)), ([word(), word()], (0, 0, 0)),
                             ([word("")], (0, 1, 0)), ([word("x", score=".989999")], (0, 0, 0)),
                             ([word("x")], (0, 1, 1))]:
            c = m.measure(example(), words)
            self.assertEqual((c["exact"], c["high_wrong"], c["high_wrong_answer"]), flags)
        self.assertTrue(m.measure(example("blank"), [])["exact"])
        self.assertFalse(m.measure(example("blank"), [word("")])["exact"])
        self.assertTrue(m.measure(example("pair"), [word(box=(20, 10, 200, 40))])["singleton_overlaps_both"])

    def test_strict_gate_and_equal_safeguards(self):
        p = dict(pooled={v: dict(delta=0) for v in ("digits", "code", "bn", "en")},
                 seeds={s: dict(amount=dict(delta=1)) for s in m.SEEDS})
        p["pooled"]["amount"] = dict(interval_pp=[0.1, 5.])
        errors = {a: dict(agreement=dict(amount=dict(errors=5, n=3072))) for a in m.ARMS}
        self.assertTrue(m.decision({m.PRIMARY: p}, errors)["advance_marks"])
        for scope in ("digits", "bn", "en", "code"):
            changed = deepcopy(p)
            changed["pooled"][scope]["delta"] = -1
            self.assertEqual(m.decision({m.PRIMARY: changed}, errors)["failed"], ["preserve_"+scope])
        p["pooled"]["amount"]["interval_pp"][0] = 0
        p["seeds"][1217]["amount"]["delta"] = 0
        errors["marks"]["agreement"]["amount"]["errors"] += 1
        d = m.decision({m.PRIMARY: p}, errors)
        self.assertFalse(d["advance_marks"])
        self.assertEqual(d["failed"], ["positive_lower", "all_seeds_positive", "wrong_agreement"])


@unittest.skipIf(np is None, "NumPy required for the joint bootstrap")
class PairedTests(unittest.TestCase):
    def test_shared_indices_match_independent_source_sampling(self):
        n, draws = 19, 601
        # Reverse insertion order. The same sampled index must pick up
        # all four arms, both views, both captures and all three seeds.
        x = np.random.default_rng(9).integers(0, 2, (n, 2, 2, 4, 3))
        x[0] = np.array([1, 0, 0, 1])[:, None]
        x[1] = 1-x[0]
        data = {v: {f"{i:02}": ([v], list(x[i, j])) for i in reversed(range(n))}
                for j, v in enumerate(("amount", "digits"))}
        both, paired = m.estimate(data, draws=draws)
        index = np.random.Generator(np.random.PCG64(8601)).integers(0, n, (draws, n))
        for j, v in enumerate(("amount", "digits")):
            for a, arm in enumerate(m.ARMS):
                self.assertEqual(both[arm]["pooled"][v]["exact"], np.all(x[:, j, :, a], axis=1).sum())
            for name, values in [(v, x[:, j].min(axis=1)), (v+"/original", x[:, j, 0]),
                                 (v+"/jpeg65", x[:, j, 1])]:
                d, m1, c, j1 = values.transpose(1, 0, 2)
                for contrast, expected in {"marks-digits": m1-d, "joint-marks": j1-m1,
                                            "jpeg-digits": c-d, "joint-jpeg": j1-c,
                                            "interaction": (j1-c)-(m1-d)}.items():
                    for k, seed in enumerate((*m.SEEDS, None)):
                        block = paired[contrast]
                        result = (block["seeds"][seed] if seed else block["pooled"])[name]
                        step = expected if seed is None else expected[:, k:k+1]
                        direct = 100*step[index].sum(axis=(1, 2))/step.size
                        self.assertEqual(result["interval_pp"], np.percentile(direct, [2.5, 97.5]).tolist())
                        self.assertEqual(result["delta"], step.sum())
                        self.assertEqual(result["n"], step.size)
                        self.assertEqual(result["up"], (step.sum(axis=1) > 0).sum())
                        if contrast == "interaction":
                            self.assertGreaterEqual(min(result["minus_two"], result["plus_two"]), 1)
                        else:
                            self.assertEqual(result["gained"], (step > 0).sum())
                            self.assertEqual(result["lost"], (step < 0).sum())
        data["digits"].pop("01")
        with self.assertRaises(ValueError):
            m.estimate(data, draws=2)

    def test_both_captures_and_single_agreement_opportunities(self):
        # Replace only the fixed roster check. Every synthetic source
        # retains the exact number of views and paired capture semantics.
        counts = dict(ONE, single=2)
        refs = references(counts)
        data = streams(len(refs))
        first = example()["group"]
        for arm in m.ARMS:
            for seed in m.SEEDS:
                for i, r in enumerate(refs):
                    words = [dict(w, score=1) for w in r["words"]]
                    if r["view"] == "amount" and arm == "digits":
                        if (r["group"] == first) == (r["capture"] == "original"):
                            words = [word("A\u0301" if seed == 1219 else "Á")]
                    elif r["view"] == "pair":
                        words = [word("x", (20, 10, 240, 40))]
                    elif r["view"] == "blank":
                        words = [word("")]
                    elif r["view"] == "en" and arm == "joint" and r["capture"] == "original":
                        words = []
                    data[arm][seed][i] = words
        with patch.object(m, "COUNTS", counts), patch.object(m, "_population"):
            result = m.score(refs, data)
        primary = result["primary"]
        self.assertEqual([primary[k] for k in ("n", "sources", "before", "after", "gained", "lost")],
                         [6, 2, 0, 6, 6, 0])
        self.assertEqual(primary["interval_pp"], [100., 100.])
        self.assertEqual(result["bootstrap"]["draws"], 5000)
        self.assertEqual(result["decision"]["wrong_agreement"], {"digits": 2, "marks": 0})
        self.assertEqual(result["decision"]["agreement_captures"], 4)
        self.assertTrue(result["decision"]["advance_marks"])
        t = result["across"]["digits"]
        self.assertEqual(t["pooled"]["amount"]["high_wrong"], 6)
        self.assertEqual(t["pooled"]["pair"]["singleton_overlaps_both"], 6)
        self.assertEqual(t["agreement"]["pair"]["errors"], 2)
        self.assertEqual(t["pooled"]["blank"]["detected"], 6)
        self.assertEqual(t["agreement"]["blank"]["covered"], 0)
        self.assertEqual(result["paired"]["joint-marks"]["pooled"]["en"]["lost"], 3)
        self.assertEqual(result["both"]["digits"]["pooled"]["amount"],
                         dict(n=6, exact=0, original_only=3, jpeg65_only=3, neither=0))
        text = json.dumps(result, sort_keys=True, allow_nan=False, ensure_ascii=False)
        for forbidden in (AMOUNT, DIGITS, first, refs[0]["id"], "Sunroof", "Á"):
            self.assertNotIn(forbidden, text)

    def test_single_high_error_blocks_an_otherwise_clear_gain(self):
        counts = dict(ONE, single=8)
        refs = references(counts)
        data = streams(len(refs))
        first = example()["group"]
        for arm in m.ARMS:
            for seed in m.SEEDS:
                for i, r in enumerate(refs):
                    value = [dict(w, score=1) for w in r["words"]]
                    if r["view"] == "amount":
                        if arm == "digits" and r["capture"] == "jpeg65":
                            value = [word("x", score=".98")]
                        if arm == "marks" and r["group"] == first and r["capture"] == "original":
                            # Identical spelling but misplaced for all three readers.
                            value = [word(box=RIGHT)]
                    if r["view"] == "code" and seed == 1218:
                        # An extra original miss on an already failed source.
                        if arm == "marks" or r["capture"] == "jpeg65":
                            value = []
                    data[arm][seed][i] = value
        with patch.object(m, "COUNTS", counts), patch.object(m, "_population"):
            out = m.score(refs, data)
        self.assertGreater(out["primary"]["interval_pp"][0], 0)
        self.assertEqual(out["decision"]["failed"], ["wrong_agreement"])
        self.assertEqual(out["decision"]["wrong_agreement"], {"digits": 0, "marks": 1})
        self.assertEqual(out["decision"]["both_capture_changes"]["code"], 0)
        self.assertEqual(out["paired"][m.PRIMARY]["pooled"]["code/original"]["lost"], 1)
        self.assertEqual(out["across"]["marks"]["agreement"]["amount"]["wrong_position"], 1)
