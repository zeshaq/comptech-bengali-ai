"""Invented character decisions, control offers and bounded paired resampling."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from . import print_verify96_study as study, test_print_amounts86_metrics as fixture
else:
    import print_verify96_study as study
    import test_print_amounts86_metrics as fixture

m, data = study.metrics, study.data
truth, digits = fixture.AMOUNT, fixture.DIGITS
example, word = fixture.example, fixture.word


def raw(uid, value=truth):
    return dict(id=uid, offer=value, reason=None, texts=[value, value], logits=[.0625, 1.])


class Checks(unittest.TestCase):
    def test_eligibility(self):
        item = dict(id="a")
        row = raw("a")
        m.validate(row, item)
        for texts, logits, cause in ((["0", "০"], [.25, .5], "disagree"),
                                    (["", ""], [1., .5], "empty"),
                                    (["0", ""], [0., .5], "unsupported")):
            candidate = dict(row, texts=texts, logits=logits, offer=None, reason=cause)
            m.validate(candidate, item)
            with self.assertRaises(ValueError):
                m.validate(dict(candidate, offer=texts[0]), item)
        for changes in (dict(id="b"), dict(offer=digits), dict(logits=[1., .1]),
                        dict(logits=[1., float("nan")]), dict(reason="empty"), dict(texts=["0"*65]*2),
                        dict(texts=["A"]*2, offer="A"), dict(label=True)):
            with self.assertRaises(ValueError):
                m.validate(dict(row, **changes), item)

    def test_control(self):
        for key in ("blank", "code", "pair", "en", "bn"):
            ref, obs = example(key), raw("a")
            self.assertEqual(m.proposal(ref, [], obs)["outside"], 1)
            candidate = m.comparison(ref, [word()], truth)
            self.assertEqual(candidate["outside_agreement"], 1)
            self.assertEqual(candidate["joint_exact"], 0)
            self.assertEqual(m.individual(ref, truth, .0625)["outside_eligible"], 1)

    def test_wrong_matches_and_missed_regions(self):
        ref = example()
        for box, score in ((fixture.LEFT, ".99"), (fixture.RIGHT, ".8")):
            c = m.comparison(ref, [word(digits, box, score=score)], digits)
            self.assertEqual(c["shared_wrong"], 1)
            self.assertEqual(c["high_wrong"], int(score == ".99"))
        self.assertEqual(m.comparison(ref, [word(truth, fixture.RIGHT)], truth)["joint_exact"], 0)
        self.assertEqual(m.comparison(ref, [], truth)["inconclusive"], 1)
        withheld = dict(raw("a"), offer=None, reason="unsupported", logits=[-.5, .5])
        self.assertEqual(m.proposal(ref, [], withheld)["raw_agree_withheld"], 1)
        self.assertEqual(m.individual(ref, truth, -.5)["eligible_exact"], 0)
        self.assertEqual(m.individual(ref, truth, -.5)["exact"], 1)

    def test_paired(self):
        rows = dict(z=[(0, 1)]*6, a=[(0, 1)]*3+[(1, 0)]*3)
        c = m.paired(rows, 2)
        self.assertEqual((c["gained"], c["lost"], c["delta_pp"]), (9, 3, 50))
        self.assertEqual((c["groups_up"], c["groups_down"], c["groups_tied"]), (1, 0, 1))
        self.assertEqual(c["interval_pp"], [0, 100])
        with self.assertRaises(ValueError):
            m.paired(dict(g=[(0, 1)]*5), 1)

    def test_artificial_population(self):
        refs = fixture.references(m.old.COUNTS)
        checker, shapes, stream = [], [], []
        for ref in refs:
            value = digits if ref["view"] == "digits" else truth
            sample = raw(ref["id"], value)
            if ref["view"] not in m.old.SINGLE and ref["view"] != "pair":
                sample.update(offer=None, reason="unsupported", logits=[0., 0.])
            checker.append(sample)
            miss = dict(token=None, reason="ambiguous")
            shapes.append(dict(id=ref["id"], boxes=[list(fixture.LEFT)], tight=miss, pad=miss))
            stream.append([word(value)])
        controls = {arm: dict.fromkeys(m.old.SEEDS, stream) for arm in m.ARMS}
        with patch.object(m.old, "_population"):
            report = m.score(refs, controls, shapes, checker)
        self.assertEqual(report["primary"]["interval_pp"], [100, 100])
        self.assertEqual(report["primary"]["learned"], 9216)
        self.assertEqual([key for key, ok in report["gates"].items() if not ok], ["no_offer_pair"])
        self.assertEqual(report["proposals"]["learned"]["pair"]["outside"], 256)
        self.assertEqual(report["methods"]["learned"]["joint"]["1217"]["pair"]["outside_agreement"], 256)
        self.assertEqual(report["unanimous"]["learned"]["marks"]["digits"]["unanimous"], 3072)
        self.assertEqual(report["raw"]["9602"]["code"]["eligible"], 0)

    def test_bound_raw_files(self):
        with TemporaryDirectory() as td:
            folder = Path(td)
            items = [dict(id="a"), dict(id="b")]
            predictions = folder/"predictions.jsonl"
            predictions.write_bytes(b"".join(data.encoded(raw(k["id"])) for k in items))
            stamp = datetime.now(timezone.utc)
            meta = dict(timestamp=stamp.isoformat(), batch_seconds=[.5]*126, predictions=data.digest(predictions),
                        models="lock", arrays=study.ARRAYS, inputs=study.INPUTS, sources={}, environment=study.CPU,
                        batch=64, n=8064)
            summary = folder/"summary.json"
            summary.write_bytes(data.encoded(meta))
            for p in (predictions, summary):
                p.chmod(0o600)
            observe = lambda rows, after: study.learned(folder, data.digest(summary), "lock", after, rows, {})
            self.assertEqual(observe(items, 0)[1], 63)
            with self.assertRaises(ValueError):
                observe(items[::-1], 0)
            with self.assertRaises(ValueError):
                observe(items, stamp.timestamp())
            predictions.write_bytes(b"")
            with self.assertRaises(ValueError):
                observe(items, 0)

    def test_study_pins(self):
        self.assertEqual(study.source_pin(), sha256(study.encode(study.sources())).hexdigest())
        self.assertEqual(len(m.TAGS), 6)
        self.assertEqual(study.sources()["fit"]["VERIFY96.md"], data.PROTOCOL)


if __name__ == "__main__":
    unittest.main()
