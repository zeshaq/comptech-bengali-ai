"""Invented OCR streams and Reader glyph results. No real images or checkpoints."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import reader_amount94_study as study, test_print_amounts86_metrics as fixture
else:
    import reader_amount94_study as study
    import test_print_amounts86_metrics as fixture

m = study.metrics
example, word, left, right = fixture.example, fixture.word, fixture.LEFT, fixture.RIGHT
truth, typo = fixture.DIGITS, fixture.DIGITS[:-1]+"৬"
amount = SimpleNamespace(ALPHABET="০১২৩৪৫৬৭৮৯0123456789.,+-−", MAX_GLYPHS=24)


class Pairs(unittest.TestCase):
    def test_entire_literal(self):
        ref = example("digits")
        for pred, token, expected in [
            ([word(truth)], truth, "joint_exact"),
            ([word(typo)], typo, "located_wrong_agreement"),
            ([word(truth[1:])], truth[1:], "located_wrong_agreement"),
            ([word(typo, right)], typo, "misplaced_agreement"),
            ([word(truth, right)], truth, "misplaced_agreement"),
            ([word(typo)], truth, "recovery"),
            ([word(typo, right)], truth, "other"),
            ([word(truth)], typo, "challenge"),
            ([word(typo)], "01234567", "other"),
            ([], truth, "inconclusive"),
            ([word("")], truth, "inconclusive"),
            ([word(truth)], None, "inconclusive"),
        ]:
            c = m.compare(ref, pred, token)
            self.assertEqual([e for e in m.PARTS if c[e]], [expected])
            self.assertEqual(c["shared_wrong"], int(bool(pred) and token != truth and token == pred[0]["text"]))
            self.assertEqual(c["empty_text"], int(bool(pred) and not pred[0]["text"]))
        w = fixture.AMOUNT[1:]
        self.assertEqual(m.compare(example(), [word(w)], w)["high_wrong"], 1)
        self.assertEqual(m.compare(example(), [word(w, score=".989999999")], w)["high_wrong"], 0)
        with self.assertRaises(ValueError):
            m.compare(ref, [word(truth), word(typo)], truth)

    def test_location(self):
        ref = example("digits")
        for end in (69, 70):
            self.assertEqual(m.compare(ref, [word(truth, (20, 10, end, 40))], truth)["joint_exact"], end == 70)
        for kind in ("en", "bn", "blank", "pair", "code"):
            ref = example(kind)
            c = m.compare(ref, [word(truth)], truth)
            self.assertEqual(dict(c), dict(n=1, region=1, token=1, outside=1, empty_text=0))
            self.assertEqual(m.shape(ref, [left], dict(token=truth, reason=None))["exact"], 0)

    def test_three_way(self):
        ref = example("digits")
        for score in (".99", ".98999999"):
            w = word(typo, score=score)
            self.assertEqual(m.consensus(ref, [[w]]*3, typo)["unanimous_wrong"], score == ".99")
            self.assertEqual(m.consensus(ref, [[w], [w], [word(truth)]], typo)["unanimous"], 0)
        with self.assertRaises(ValueError):
            m.consensus(ref, [[word(typo)], [word(typo)], [word(typo, right)]], typo)

    def test_pairs_stay_together(self):
        event = m.EVENTS[1]
        zero = dict.fromkeys(m.EVENTS, 0)
        one = dict(zero, **{event: 1})
        gain, loss = dict(tight=zero, pad=one), dict(tight=one, pad=zero)
        table = {"z": [gain]*6, "a": [loss]*3+[gain]*3}
        out = m.contrast(table, 2)[event]
        self.assertEqual(out, dict(tight=3, pad=9, gained=9, lost=3, delta=6, delta_pp=50, interval_pp=[0, 100]))
        with self.assertRaises(ValueError):
            m.contrast({"z": [gain]*5}, 1)

    def test_complete_artificial_series(self):
        refs = fixture.references(m.old.COUNTS)
        obs, series = [], []
        for i, ref in enumerate(refs):
            ref.update(script=m.old.DESIGN["script"][i%4], format=m.old.DESIGN["format"][i%2])
            if ref["view"] == "amount":
                ref["words"][0]["text"] = truth
            series.append([word(typo)])
            obs.append(dict(id=ref["id"], boxes=[list(left)], tight=dict(token=typo, reason=None),
                            pad=dict(token=truth, reason=None)))
        streams = {a: dict.fromkeys(m.old.SEEDS, series) for a in m.old.ARMS}
        # This fixture cycles invented factors to exercise the aggregation, outside the real design grid.
        with patch.object(m.old, "_groups"):
            d = m.score(refs, streams, obs)
            c = d["primary"]
            self.assertEqual(c["wrong_given_agreement"], 1)
            self.assertEqual(c["high_wrong"], 9216)
            self.assertEqual(c["shared_wrong_sources"], 1536)
            self.assertEqual(d["unanimous"]["tight"]["marks"]["amount"]["unanimous_wrong"], 3072)
            self.assertEqual(d["shapes"]["pad"]["code"]["outside"], 768)
            self.assertEqual(d["methods"]["pad"]["marks"]["1218"]["amount"]["recovery_sources"], 1536)
            self.assertEqual(d["secondary"]["recovery"]["interval_pp"], [100, 100])
            self.assertEqual(d["secondary"]["shared_wrong"]["delta"], -9216)
            with self.assertRaises(ValueError):
                m.score(refs, streams, [dict(obs[0], boxes=[list(right)]), *obs[1:]])


class Seals(unittest.TestCase):
    def setUp(self):
        self.row = dict(id="x", boxes=[[1, 1, 512, 32]],
                        tight=dict(box=[1, 1, 512, 32], token=truth, reason=None),
                        pad=dict(box=[0, 0, 512, 34], token=None, reason="ambiguous"))

    def test_boxes_and_tokens(self):
        study.validate(self.row, "x", amount)
        for edit in [dict(box=[0, 0, 512, 33]), dict(reason=None), dict(reason="no_region"),
                     dict(token="1"), dict(token="৳1", reason=None), dict(token="1"*25, reason=None),
                     dict(reason=""), dict(box=[0., 0, 512, 34])]:
            bad = deepcopy(self.row)
            bad["pad"].update(edit)
            with self.assertRaises(ValueError):
                study.validate(bad, "x", amount)
        for change in (dict(boxes=[]), dict(boxes=[[1, 1, 513, 32]]), dict(id="y"), dict(text="")):
            with self.assertRaises(ValueError):
                study.validate(dict(self.row, **change), "x", amount)

    def test_reason_and_limits(self):
        blank = dict(box=[], token=None, reason="no_region")
        study.validate(dict(id="x", boxes=[], tight=blank, pad=blank), "x", amount)
        big = dict(box=[0, 0, 512, 65], token=None, reason="over_limit")
        study.validate(dict(id="x", boxes=[big["box"]], tight=big, pad=dict(big, box=[0, 0, 512, 67])), "x", amount)
        with self.assertRaises(ValueError):
            study.validate(dict(id="x", boxes=[], tight=blank, pad=dict(blank, token=truth)), "x", amount)

    def test_pins_and_encoding(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"rows"
            for raw, ok in [(study.encode(self.row), True), (b'{"k":0,"k":1}\n', False), (b'{}', False)]:
                path.write_bytes(raw)
                path.chmod(0o600)
                pin = sha256(raw).hexdigest()
                if ok:
                    self.assertEqual(study.verified(path, pin, True), [self.row])
                else:
                    with self.assertRaises(ValueError):
                        study.verified(path, pin, True)
                with self.assertRaises(ValueError):
                    study.verified(path, "0"*64)
        self.assertEqual(len(study.source_pin()), 64)
