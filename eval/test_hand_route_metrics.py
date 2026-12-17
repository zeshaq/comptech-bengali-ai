"""Synthetic checks for paired gate metrics. No model or private data needed."""
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from . import hand_route_metrics as m
else:
    import hand_route_metrics as m


class ReadAndScore(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.items, self.refs = [], []
        for i, kind in enumerate(("mixed", "blank")):
            for key in ("digits", kind):
                for v in m.panel.VIEWS:
                    row = dict(id=str(len(self.items)))
                    self.items.append(row)
                    self.refs.append(dict(row, sheet=f"private-{i}", group=f"g{i}", kind=key, view=v,
                                          label="০৪" if key == "digits" else ""))
        self.paths = {a: {s: root / f"{a}-{s}" for s in m.SEEDS} for a in m.ARMS}
        for arm, paths in self.paths.items():
            for path in paths.values():
                lines = []
                for i, text in enumerate(["০৪"]*3 + ["৭"]*3 + ["০৪", "৪", "", "", "৩", "৪"]):
                    gate = .9
                    if arm == "repeat" and i == 5:
                        gate = .49
                    if arm == "intruder" and i in (3, 4, 5, 6):
                        gate = .499
                    lines.append(json.dumps(dict(id=str(i), hyp=text, ctc=.99, gate=gate)))
                path.write_text("\n".join(lines) + "\n")
        self.one = self.paths["repeat"][1217]
        self.hashes = {a: {s: m.panel.digest(p.read_bytes()) for s, p in ps.items()} for a, ps in self.paths.items()}
        loader = patch.object(m.panel, "load", return_value=(self.items, self.refs))
        loader.start()
        self.addCleanup(loader.stop)

    def test_retention_and_selective_precision(self):
        out = m.score_pinned(None, self.paths, self.hashes)
        always = out["baseline"]["all"]
        self.assertEqual((always["n"], always["accepted"], always["referred"]), (36, 30, 6))
        self.assertEqual((always["accepted_exact"], always["accepted_wrong"], always["leaked"]), (12, 3, 15))
        self.assertEqual(always["percent"]["precision"], 100*12/30)
        arm = out["arms"]["intruder"]["0.50"]
        counts = arm["all"]
        self.assertEqual((counts["accepted_exact"], counts["lost_exact"], counts["leaked"]), (9, 3, 6))
        self.assertEqual((counts["empty"], counts["withheld_nonempty"], counts["referred"]), (6, 12, 18))
        self.assertEqual((counts["ctc99_empty"], counts["ctc99_raw_error"], counts["ctc99_accepted_error"]),
                         (6, 18, 9))
        self.assertEqual(counts["percent"]["precision"], 50)
        self.assertEqual(counts["percent"]["positive_exact"], 50)
        self.assertEqual(arm["groups"]["joint"], 3)
        self.assertEqual(arm["by_kind_view"]["blank"]["normal"]["empty"], 3)
        self.assertEqual(arm["by_seed"]["1217"]["by_kind"]["mixed"]["referred"], 3)
        more = out["arms"]["intruder"]["0.99"]["all"]
        self.assertEqual((more["referred"], more["accepted_exact"]), (36, 0))
        self.assertIsNone(more["percent"]["precision"])
        pairs = out["comparisons"]["intruder_minus_repeat"]
        result = pairs["0.50"]["mixed_leak"]
        self.assertEqual((result["gained"], result["lost"]), (0, 6))
        self.assertEqual(result["delta_pp"], -100*2/3)
        # The only mixed group belongs to a single sheet. All seeds move together.
        self.assertEqual(result["paired_95_pp"], [-100*2/3]*2)
        self.assertGreater(result["undefined_draws"], 0)
        self.assertIsNone(pairs["0.99"]["precision"]["paired_95_pp"])
        self.assertEqual(pairs["0.99"]["precision"]["undefined_draws"], m.DRAWS)
        self.assertEqual(out["comparisons"]["intruder_minus_baseline"]["0.90"]["positive_exact"]["lost"], 3)
        raw = json.dumps(out, allow_nan=False, ensure_ascii=False)
        self.assertNotIn("private-", raw)
        self.assertNotIn("০৪", raw)

    def test_exact_threshold_and_empty_decisions(self):
        r = self.refs[0]
        for threshold in m.CUTS:
            cut = Decimal(threshold)
            got = m.field(r, ("০৪", Decimal("0.9"), cut), cut)
            self.assertEqual((got["accepted_exact"], got["ctc90"], got["ctc99"]), (1, 1, 0))
            got = m.field(r, ("০৪", Decimal(".8"), cut-Decimal("1e-24")), cut)
            self.assertEqual((got["lost_exact"], got["withheld_nonempty"]), (1, 1))
            got = m.field(self.refs[-1], ("", Decimal("1"), cut), cut)
            self.assertEqual((got["accepted"], got["gate_pass"], got["referred"], got["accepted_exact"]),
                             (0, 1, 1, 0))
        long = m.field(self.refs[-1], ("০১২৩৪৫৬", Decimal(0), Decimal(0)), None)
        self.assertEqual(long["leaked"], 1)

    def test_tamper_and_specialist_mismatch(self):
        data = self.one.read_text()
        self.one.write_text(data.replace('"ctc": 0.99', '"ctc": 0.990000000000000001', 1))
        with self.assertRaisesRegex(ValueError, "Changed gate"):
            m.score_pinned(None, self.paths, self.hashes)
        with self.assertRaisesRegex(ValueError, "Changed transcription"):
            m.score(None, self.paths)
        self.one.write_text(data.replace('"hyp": ""', '"hyp": "\\u09e6"', 1))
        with self.assertRaisesRegex(ValueError, "Changed transcription"):
            m.score(None, self.paths)
        self.hashes["intruder"][1219] = None
        with self.assertRaises(ValueError):
            m.score_pinned(None, self.paths, self.hashes)
        self.paths["distinct"].pop(1218)
        with self.assertRaises(ValueError):
            m.score(None, self.paths)

    def test_bad_rows(self):
        lines = self.one.read_text().splitlines()
        for item in ('"a"', "0", "1", "null", "true", "-1e-400", "1.000000000000001", "NaN", "Infinity"):
            self.one.write_text("\n".join(lines).replace('"gate": 0.9', '"gate": '+item, 1))
            with self.assertRaises(ValueError):
                m.read(self.items, self.one)
        malformed = [lines[::-1], lines[:-1], lines+[lines[0]], [lines[1]]+lines[1:]]
        for extra in ('"gate": 0.9,', '"new": true,'):
            malformed.append([lines[0].replace("{", "{"+extra, 1)] + lines[1:])
        for text in ("01", "৭ ", "৯\n", None):
            malformed.append([json.dumps(dict(json.loads(lines[0]), hyp=text))] + lines[1:])
        for bad in malformed:
            self.one.write_text("\n".join(bad))
            with self.assertRaises(ValueError):
                m.read(self.items, self.one)

    def test_pooled_precision_uses_both_resampled_denominators(self):
        sheets = {"a": Counter(accepted_exact=5, accepted=7), "b": Counter(accepted_exact=1, accepted=2)}
        other = {"a": Counter(accepted_exact=3, accepted=3), "b": Counter(accepted_exact=0, accepted=1)}
        draws = [[0, 0], [0, 1], [1, 1]]
        result = m.delta(m.resample(sheets, draws), m.resample(other, draws), "accepted_exact", "accepted")
        self.assertAlmostEqual(result["delta_pp"], 100*(3/4-6/9))
        self.assertEqual(result["paired_95_pp"], [-50., 200/7])
