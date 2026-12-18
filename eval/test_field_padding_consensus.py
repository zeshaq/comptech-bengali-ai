from decimal import Decimal
from unittest import TestCase

if __package__:
    from . import field_padding_consensus as audit
else:
    import field_padding_consensus as audit


class Agreement(TestCase):
    def test_common_mistakes(self):
        full, low = Decimal(".99"), Decimal(".989999999999999999")
        refs = [dict(kind="digits", label="০১")]*5+[dict(kind="mixed", label="")]
        rows = [(s, full, full) for s in ("০১", "১", "", "০১", "০১", "১")]
        streams = {n:list(rows) for n in audit.trial.m.SEEDS}
        streams[1218][3] = ("০১", low, full)
        streams[1219][4] = ("০১", full, low)
        self.assertEqual(audit.tally(refs, streams), dict(inputs=6, identical_nonempty=5, high=3, correct=1,
                                                         wrong=2, wrong_by_kind=dict(digits=1, mixed=1)))

    def test_no_majority_vote_or_missing_seed(self):
        row = "২", Decimal(1), Decimal(1)
        streams = {s:[row] for s in audit.trial.m.SEEDS}
        streams[1219] = [("৩", *row[1:])]
        refs = [dict(kind="digits", label="২")]
        self.assertEqual(audit.tally(refs, streams)["wrong"], 0)
        del streams[1219]
        with self.assertRaises(ValueError):
            audit.tally(refs, streams)
