"""Complete mocked pages with known abstentions and field-level transitions."""
from copy import deepcopy
import unittest
from test_role93_model import READY, data, mock

if READY:
    import role93_model as model
    import role93_score as score


@unittest.skipUnless(READY, "Torch CPU environment required")
class Transitions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages, cls.refs = zip(*data.benchmark(mock(32)))
        cls.predictions = []
        for row, key in zip(cls.pages, cls.refs, strict=True):
            candidates = model.base.candidates(row["text"])
            probs = {tag: [[float(a), float(b)] for a, b in
                           [data.BITS[c["form"]] if tag.startswith("separate") else (0, 0)
                            for c in key["occurrences"]]] for tag in model.TAGS}
            choices = model.decisions(row["text"], candidates, probs)
            cls.predictions.append(dict(id=row["id"], probabilities=probs, answers=choices))

    def test_known_transition(self):
        first = model.base.candidates(self.pages[0]["text"])[0][1]
        out = score.score(self.pages, self.refs, self.predictions, {first}, "")
        self.assertTrue(out["advance"])
        self.assertEqual(out["primary"]["delta"], 768)
        self.assertEqual(out["primary"]["interval_pp"], [50., 50.])
        self.assertEqual(out["sensitivity"]["n"], 15*96)
        self.assertEqual(out["paired"]["all"]["gained"], 768)
        self.assertEqual(out["paired"]["all"]["lost"], 0)
        self.assertEqual(out["methods"]["direct"]["all"]["omitted"], 768)
        self.assertEqual(out["methods"]["separate"]["all"]["complete_pages"], 512)
        self.assertEqual(out["methods"]["separate"]["all"]["complete_field_blocks"], 48)
        self.assertEqual(out["overlap"]["unknown_labels"], 384)
        self.assertEqual(out["overlap"]["unknown_occurrences"], 3072)
        self.assertEqual(out["overlap"]["shared_typed"], 1)
        self.assertEqual(out["overlap"]["unknown_blocks"], 16)

    def test_non_invariant(self):
        pred = deepcopy(self.predictions)
        row = next(r for r in pred if any(r["answers"]["separate"].values()))
        row["answers"]["separate"] = row["answers"]["null"]
        with self.assertRaisesRegex(ValueError, "non-invariant"):
            score.score(self.pages, self.refs, pred, set(), "")

    def test_wrong_span_and_duplicated_ids(self):
        page, ref = next((p, r) for p, r in zip(self.pages, self.refs) if r["answers"]["id"])
        key = deepcopy(ref)
        key["answers"]["id"]["start"] += 1
        selection = {data.MAPPING[k]: a and a["line"] for k, a in ref["answers"].items()}
        self.assertEqual(score.detail(page, selection, key)["id"]["wrong_line"], 1)
        with self.assertRaisesRegex(ValueError, "identity"):
            score.score(self.pages, self.refs, [self.predictions[1], *self.predictions[1:]], set(), "")

    def test_block_sampling(self):
        blocks = {b: dict(direct=3, separate=4 if b == 0 else 3) for b in range(16)}
        self.assertEqual(score.intervals(blocks)["interval_pp"], [0, 3*100/(96*16)])
        self.assertIsNone(score.intervals(blocks, set()))
        blocks[0]["separate"] = 97
        with self.assertRaises(ValueError):
            score.intervals(blocks)
