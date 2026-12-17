"""Constructed cases only. No study inputs or reader outputs required."""
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if __package__:
    from . import printed_join_diagnostic as d
else:
    import printed_join_diagnostic as d


def word(text, left, right, probability=".99"):
    return dict(box=[left, 0, right, 10], text=text, score=Decimal(probability))


def readers(*rows):
    return dict(zip(d.SEEDS, rows if len(rows) > 1 else rows*3, strict=True))


PAIR = [word("০২", 0, 20), word("05", 24, 44)]
DELTA = np.ones((10, 68), dtype=bool)


class Diagnostic(unittest.TestCase):
    def test_iou_tie_ignores_text_and_includes_threshold(self):
        # The first half is matched at IoU=0.5 even though only the second is correct.
        gold = [word("7", 0, 40), word("y", 80, 90)]
        wrong = [word("x", 0, 20), word("7", 20, 40), word("২3p", 42, 62, ".989999")]
        _, reads = d.band(gold, (), None, readers(wrong))
        c = reads[d.SEEDS[0]]
        self.assertEqual((c["missed"], c["wrong_matched"], c["extras"]), (1, 1, 2))
        self.assertEqual((c["high"], c["high_wrong"], c["high_extras"], c["high_wrong_matched"]),
                         (2, 2, 1, 1))
        self.assertEqual((c["extra_digit_regions"], c["extra_digits"], c["high_extra_digits"]), (2, 3, 1))

    def test_empty_text_extra_is_not_missed(self):
        _, reads = d.band([], (), None, readers([word("", 2, 4)]))
        c = reads[d.SEEDS[0]]
        self.assertEqual((c["extras"], c["high_extras"], c["extra_digit_regions"], c["missed"]), (1, 1, 0, 0))

    def test_full_vs_digits_vs_values(self):
        rows = readers([word("০২05", 0, 44)], [word("০২-05", 0, 44)], [word("0205", 0, 44, ".4")])
        geo, by_seed = d.band(PAIR, (0, 1), DELTA, rows)
        self.assertEqual((geo["pairs"], geo["joined"], geo["joined_word_contacts"]), (1, 1, 2))
        self.assertEqual([sum(c[k] for c in by_seed.values()) for k in
                          ("joined", "pair_exact", "join_extra", "join_exact", "join_digits",
                           "join_values", "join_high_exact", "join_high_values")], [3, 0, 3, 1, 2, 3, 1, 2])
        _, lost = d.band(PAIR, (0, 1), DELTA, readers([word("২05", 0, 44)]))
        self.assertFalse(lost[d.SEEDS[0]]["join_values"])

    def test_split_and_flank_in_denominator(self):
        gold = PAIR+[word("z", 48, 58)]
        geo, counts = d.band(gold, (0, 1), DELTA, readers([word("০", 0, 9), word("২05z", 10, 58)]))
        self.assertEqual((geo["joined_with_split"], geo["joined_with_flank"], geo["joined_word_contacts"]),
                         (1, 1, 3))
        self.assertEqual(counts[d.SEEDS[0]]["joined"], 1)
        self.assertEqual(counts[d.SEEDS[0]]["join_exact"], 0)

    def test_matched_join_retained_and_ink_required(self):
        rows = readers([word("০২05", 0, 25)])
        geo, counts = d.band(PAIR, (0, 1), DELTA, rows)
        self.assertEqual(geo["joined"], 1)
        c = counts[d.SEEDS[0]]
        self.assertEqual((c["join_extra"], c["join_exact"], c["high_wrong_matched"]), (0, 1, 1))
        delta = DELTA.copy()
        delta[:, 24] = False
        geom, _ = d.band(PAIR, (0, 1), delta, rows)
        self.assertEqual((geom["joined"], geom["box_joined"]), (0, 1))

    def test_changes_count_pairs_and_readers_separately(self):
        partial = [PAIR[0], word("00", 24, 44)]
        before = d.band(PAIR, (0, 1), DELTA, readers(PAIR, partial, PAIR))
        after = d.band(PAIR, (0, 1), DELTA, readers([word("০২05", 0, 44)]))
        changes = d.transitions(before, after)
        self.assertEqual((changes["new_join"], changes["all_exact_to_join"],
                          changes["exact_pair_to_join"], changes["exact_pair_to_high_concat"]), (1, 0, 2, 2))
        self.assertEqual(d.transitions(after, before)["resolved_join"], 1)

    def test_reader_geometry_and_score_identity(self):
        with self.assertRaisesRegex(ValueError, "geometry"):
            d.band(PAIR, (0, 1), DELTA, readers(PAIR, PAIR, []))
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"scores"
            p.mkdir()
            for name, (filename, _) in d.SCORES.items():
                (p/filename).write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "Unexpected score"):
                    d.report(p.parent, name)

    def test_prediction_hashes_bound_to_both_receipts_and_bytes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pin = d.sha256(b"{}\n").hexdigest()
            seed = str(d.SEEDS[0])
            arm = d.spacing.ARMS[0]
            report = dict(runtime={}, predictions_sha256={}, methods={})
            for s in map(str, d.SEEDS):
                path = root/"spacing59"/"reads"/s
                path.mkdir(parents=True)
                report["runtime"][s] = dict(receipts={})
                for a in d.spacing.ARMS:
                    (path/(a+".jsonl")).write_bytes(b"{}\n")
                    report["runtime"][s]["receipts"][a] = dict(sha256=pin, n=1, regions=0)
                    report["predictions_sha256"].setdefault(a, {})[s] = pin
                    report["methods"].setdefault(a, dict(seeds={}))["seeds"][s] = dict(unique=dict(emitted=0))
            args = root, "spacing59", report, d.spacing.ARMS, 1
            d.observations(*args)
            (root/"spacing59"/"reads"/seed/(arm+".jsonl")).write_bytes(b"[]\n")
            with self.assertRaisesRegex(ValueError, "Digest"):
                d.observations(*args)
            report["predictions_sha256"][arm][seed] = d.sha256(b"[]\n").hexdigest()
            with self.assertRaisesRegex(ValueError, "Runtime"):
                d.observations(*args)


if __name__ == "__main__":
    unittest.main()
