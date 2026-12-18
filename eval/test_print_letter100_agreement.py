"""Require the same field and capture in every member of a unanimous claim."""
import unittest

from . import print_letter100_agreement as replay, test_print_verify96 as fixture


class Intersection(unittest.TestCase):
    def setUp(self):
        self.refs = [dict(id=i, group=i//2, capture=replay.m.old.CAPTURES[i%2], view="letter") for i in range(4)]
        self.checker = [fixture.raw(i) for i in range(4)]
        self.streams = {a:{s:[[fixture.word()] for _ in self.refs] for s in replay.m.old.SEEDS}
                        for a in replay.m.base.ARMS}
        self.scores = dict(local=[1.,1.,2.,0.], pooled=[0.,0.,1.,2.])

    def counts(self):
        return replay.count(self.refs, self.streams, self.checker, self.scores, dict(local=1.,pooled=0.), "letter")

    def test_same_capture(self):
        self.streams["marks"][1217][0] = []
        self.streams["joint"][1218][1] = [fixture.word(score="0.98999999")]
        self.streams["joint"][1219][3] = [fixture.word(fixture.digits)]
        rows = self.counts()
        self.assertEqual(rows["unguarded"]["six_high"], dict(images=1,sources=1))
        self.assertEqual(rows["local"]["offers"], dict(images=3,sources=2))
        self.assertEqual(rows["local"]["six_high"]["images"], 0)
        self.assertEqual(rows["pooled"]["marks_high"], dict(images=1,sources=1))
        self.assertEqual(rows["pooled"]["joint_high"], dict(images=1,sources=1))
        self.assertEqual(rows["pooled"]["six_high"]["images"], 0)

    def test_empty_and_duplicate(self):
        for row in self.checker:
            row["offer"] = None
        self.assertEqual(self.counts()["local"]["any_high"]["images"], 0)
        self.refs[0]["capture"] = self.refs[1]["capture"]
        with self.assertRaises(ValueError):
            self.counts()


if __name__ == "__main__":
    unittest.main()
