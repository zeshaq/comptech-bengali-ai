"""Invented full-size panels and independent checks of paired folder resampling."""
from collections import Counter
from dataclasses import replace
from fractions import Fraction
import json
import unittest

if __package__:
    from . import line_variation_metrics as m
else:
    import line_variation_metrics as m


def panel():
    # Include exactly one unseen reference. All overlap items deliberately share
    # one folder to exercise the mass of zero-denominator draws.
    vocab = set("কখত্ ০৭07।")
    vocab.update(chr(0x400+i) for i in range(161-len(vocab)))
    characters = "".join(sorted(vocab))
    rows = []
    for w, n, strict in ((512,242,179),(768,394,323),(1024,66,62)):
        for i in range(n):
            folder = i%8 if i < strict else 0
            text = {16:"ঘ",180:"ক্ত ০৭",181:"০৭",182:"ক ।"}.get(len(rows), "ক")
            rows.append(m.pilot.Line(w,i,folder,i < strict,text))
    refs = m.pilot.References(characters,tuple(rows))
    correct = [r.text if r.text != "ঘ" else "" for r in rows]
    runs = {a:{k:correct[:] for k in m.METHODS} for a in m.ARMS}
    mistakes = dict(original=([0],[1],[2]), shape=([],[],[2]),
                    stroke=([0,3,4],[1,5],[6]), both=([7],[1],[]))
    for arm, errors in mistakes.items():
        for seed, indices in zip(m.SEEDS,errors,strict=True):
            for i in indices:
                runs[arm][seed][i] = "খ"
    a, b = runs["original"], runs["both"]
    a["greedy"][10] = "খ"
    a["beam"][11:13] = ["খ","খ"]
    a[m.SEEDS[0]][180] = "কত 07"
    b[m.SEEDS[0]][179] = "ক৭"
    b[m.SEEDS[0]][181] = "৭"
    b[m.SEEDS[0]][182] = "ক।"
    archived = {k:correct[:] for k in m.SEEDS}
    archived[m.SEEDS[1]][7] = "খ"
    return refs,runs,archived


def ordered_interval(top, bottom):
    """Convolve eight single draws with integer counts. No multiset weights or float keys."""
    states = Counter({(0,0):1})
    for _ in range(8):
        result = Counter()
        for (a,b), weight in states.items():
            for x,y in zip(top,bottom,strict=True):
                result[a+x,b+y] += weight
        states = result
    assert sum(states.values()) == 8**8
    hist = Counter()
    for (x,y), weight in states.items():
        if y:
            hist[Fraction(100*x,y)] += weight
    total = sum(hist.values())
    bounds = []
    for q in (1,39):
        pos = (q*total+39)//40
        for value,count in sorted(hist.items()):
            pos -= count
            if pos <= 0:
                bounds.append(float(value))
                break
    return dict(paired_95_pp=bounds or None,undefined_draws=8**8-total)


class Variation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs,cls.runs,cls.archived = panel()
        cls.report = m.score(cls.refs,cls.runs,archived=cls.archived)
        cls.strict = cls.report["scopes"]["strict"]

    def test_pooled_and_per_seed(self):
        pooled = self.strict["pooled"]
        self.assertEqual(self.report["primary"], "scopes/strict/pooled/contrasts/both/delta_pp/ger")
        for arm, expected in zip(m.ARMS,(6,4,9,5),strict=True):
            stats = pooled["arms"][arm]
            self.assertEqual((stats["n"],stats["g_ref"],stats["g_err"]), (1692,1692,expected))
            self.assertEqual((stats["unseen_lines"],stats["unseen_wrong"],stats["empty_output"]), (3,3,3))
            self.assertEqual(stats["exact"],1692-expected)
        for arm,delta in (("shape",-2),("stroke",3),("both",-1)):
            changes = pooled["contrasts"][arm]
            self.assertEqual(changes["delta_pp"]["ger"],100*delta/1692)
            self.assertEqual(changes["delta_counts"]["exact"],-delta)
        result = pooled["contrasts"]["both"]
        self.assertEqual((result["fewer_g"],result["tied_g"],result["more_g"]),(2,1689,1))
        self.assertEqual((result["exact_gained"],result["exact_lost"]),(2,1))
        self.assertEqual([self.strict[s]["contrasts"]["both"]["delta_counts"]["g_err"]
                          for s in m.SEEDS],[0,0,-1])
        self.assertEqual(result["folder_ger"],[-1,0,-1,0,0,0,0,1])

    def test_interaction_shared_writer_draw(self):
        pooled = self.strict["pooled"]
        den = [3*sum(line.strict and line.folder == k for line in self.refs.lines) for k in range(8)]
        self.assertEqual([r["g_ref"] for r in pooled["folders"]],den)
        # both - shape - stroke + original. The common missing character cancels.
        top = [0,1,0,-1,-1,-1,-1,1]
        effect = pooled["interaction"]
        self.assertEqual(effect["folder_ger"],top)
        self.assertEqual(effect["delta_pp"]["ger"],-200/1692)
        self.assertEqual(effect["delta_pp"]["exact"],200/1692)
        self.assertNotIn("exact_gained",effect)
        for row, numbers in ((effect,top),(pooled["contrasts"]["both"],[-1,0,-1,0,0,0,0,1])):
            self.assertEqual(row["folder_ger_pp"], [100*n/d for n,d in zip(numbers,den,strict=True)])
            self.assertEqual(row["bootstrap"]["draws"],8**8)
            self.assertEqual(row["bootstrap"]["metrics"]["ger"],ordered_interval(numbers,den))

    def test_pilot_rates_and_undefined_denominators(self):
        strict = self.strict["pooled"]["contrasts"]["both"]
        self.assertIsNone(strict["delta_pp"]["digit_script"])
        self.assertEqual(strict["bootstrap"]["metrics"]["digit_value"],
                         dict(undefined_draws=8**8,paired_95_pp=None))
        overlap = self.report["scopes"]["overlap"]["pooled"]["contrasts"]["both"]
        self.assertEqual(overlap["bootstrap"]["metrics"]["ger"]["undefined_draws"],7**8)
        self.assertEqual(overlap["folder_ger_pp"][1:], [None]*7)
        pairs = []
        for k in range(8):
            left,right,changes = m.pilot.counters()
            for i,row in enumerate(self.refs.lines):
                if row.folder != k or not row.strict:
                    continue
                for seed in m.SEEDS:
                    x,y = (self.runs[a][seed][i] for a in ("original","both"))
                    a,b = (m.pilot.measure(row.text,raw,self.refs.characters) for raw in (x,y))
                    left.update(a)
                    right.update(b)
                    changes.update(m.pilot.transitions(x,y,a,b))
            pairs.append((left,right,changes))
        self.assertEqual(strict["bootstrap"],m.pilot.intervals(pairs))
        self.assertEqual(m.pilot.summary(*map(m._sum,zip(*pairs)))["logical"],
                         self.strict["pooled"]["arms"]["original"])

    def test_normalized_digits_conjunct_and_partition(self):
        overlap = self.report["scopes"]["overlap"]["pooled"]
        b = overlap["contrasts"]["both"]
        self.assertEqual((b["changed_raw"],b["changed_normalized"]),(4,3))
        self.assertEqual((b["conj_gained"],b["conj_lost"]),(1,0))
        self.assertEqual((b["digits_ok_gained"],b["digits_ok_lost"],b["value_ok_lost"]),(1,1,1))
        self.assertEqual((b["invented_digits_gained"],b["changed_script_only"]),(1,1))
        self.assertEqual((b["literal_gained"],b["literal_lost"],b["exact_lost"]),(1,3,2))
        self.assertEqual((b["delta_counts"]["conj_ok"],b["delta_counts"]["value_ok"]),(1,-1))
        self.assertEqual(b["bootstrap"]["metrics"]["digit_value"],
                         dict(paired_95_pp=[-100/6,-100/6],undefined_draws=7**8))
        scopes = self.report["scopes"]
        for name in ("pooled",*m.METHODS):
            for arm in m.ARMS:
                all_data,strict,excluded = (scopes[s][name]["arms"][arm] for s in ("all","strict","overlap"))
                for key in all_data.keys()-{"percent"}:
                    self.assertEqual(all_data[key],strict.get(key,0)+excluded.get(key,0))

    def test_decoding_and_archive(self):
        dec = self.report["decoding"]["strict"]["original"]
        self.assertEqual(self.strict["greedy"]["arms"]["original"]["n"],564)
        ens = dec["ensemble"]
        self.assertEqual(ens["delta_counts"]["g_err"],0)
        self.assertEqual(ens["denominators"]["n"],3*564)
        self.assertEqual(dec["acoustic"]["denominators"]["n"],564)
        self.assertEqual((ens["exact_gained"],ens["exact_lost"]),(3,3))
        self.assertEqual(dec["acoustic"]["delta_pp"]["ger"],100/564)
        self.assertEqual(dec["language"]["delta_pp"]["ger"],-200/564)
        new = self.report["archived"]["strict"]["pooled"]
        self.assertEqual(new["baseline"]["g_err"],4)
        self.assertEqual(new["delta_counts"]["g_err"],2)
        self.assertEqual((new["exact_gained"],new["exact_lost"]),(1,3))
        without = m.score(self.refs,self.runs)
        self.assertNotIn("archived",without)
        self.assertEqual(without["scopes"],self.report["scopes"])
        text = json.dumps(self.report,allow_nan=False,ensure_ascii=False)
        for secret in ("ক্ত", "০৭", "ঘ", '"slot"', '"text"'):
            self.assertNotIn(secret,text)

    def test_refuse_malformed_or_incomplete_runs(self):
        original = self.runs["original"]
        def changed(x):
            return dict(self.runs,original=dict(original,prior=x))
        for invalid in [dict(self.runs,other=original), dict(self.runs,shape={}),
                        changed([""]*701),changed([""]*703),changed("ক"*702),
                        *(changed([bad]+[""]*701) for bad in (None,False,1,"ঘ","ক"*129))]:
            with self.assertRaises(ValueError):
                m.score(self.refs,invalid)
        for bad in [dict(self.archived,prior=[]),{},dict(self.archived,**{m.SEEDS[2]:[]})]:
            with self.assertRaises(ValueError):
                m.score(self.refs,self.runs,archived=bad)
        for mutation in (dict(folder=8),dict(strict=1),dict(strict=False),dict(slot=False),dict(bucket=768)):
            lines = (replace(self.refs.lines[0],**mutation), *self.refs.lines[1:])
            with self.assertRaises(ValueError):
                m.score(replace(self.refs,lines=lines),self.runs)


if __name__ == "__main__":
    unittest.main()
