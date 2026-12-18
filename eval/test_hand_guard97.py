"""Width-limited handwriting route on invented geometry and identities only."""
from fractions import Fraction
from itertools import product
import json
import unittest

from . import hand_guard97 as g


def crop(width, height, j=1):
    box = [0, 0, width, height]
    natural, bucket = g.metrics.width(box)
    return dict(box_r=box, actual_box_r=box, natural=natural, bucket=bucket, ordinal=j,
                slot=0 if bucket else None, raster_sha256="a"*64 if bucket else None)


def page(first, second):
    return dict(id="b"*64, routes=dict(base=dict(crops=first), learned=dict(crops=second)))


class Guard(unittest.TestCase):
    def test_width(self):
        for w in g.BUCKETS:
            threshold = w-16
            for i in range(-8, 9):
                # Quarter-sample increments include exact half ties at each boundary.
                x = 4*threshold+i
                natural = round(Fraction(x, 4))
                expected = next((k for k in g.BUCKETS if k >= natural+16), None)
                self.assertEqual(g.metrics.width([17, 9, x+17, 201]), (natural, expected))
        self.assertEqual(g.metrics.width([0, 0, 1, 500]), (1, 512))

    def test_cartesian(self):
        for a, b in product((*g.BUCKETS, None), repeat=2):
            choices = {"base": a, "learned": b}
            selected = choices[g.choose(a, b)]
            supported = [v for v in choices.values() if v]
            self.assertEqual(selected, min(supported, default=None))
            if a == b:
                self.assertEqual(g.choose(a, b), "base" if a is None else "learned")
            for change in g.compare([a], [selected]).values():
                self.assertEqual(change["lost"], 0)
                self.assertLessEqual(change["common_after"], change["common_before"])
        for bad in (1, True, 512., -1):
            with self.assertRaises(ValueError):
                g.choose(bad, None)

    def test_occurrences(self):
        before = [crop(1521, 48), crop(600, 48, 2), crop(45, 48, 3)]
        after = [crop(1520, 48), crop(780, 48, 2), crop(45, 48, 3)]
        schedule, raw, costs = g.decisions([page(before, after)])
        self.assertEqual(schedule, [["learned", "base", "learned"]])
        self.assertEqual([json.loads(line)["box_r"][2] for line in raw.splitlines()], [1520, 600, 45])
        self.assertEqual(costs["work"]["guard"]["columns"], 1536+768+512)
        self.assertEqual(costs["compared_to_base"]["guard"]["1536"]["added"], 1536)
        self.assertEqual(costs["compared_to_base"]["learned"]["768"]["lost"], 1)
        self.assertEqual(costs["compared_to_base"]["guard"]["768"]["lost"], 0)
        self.assertEqual(g.remap(dict(base=[before], learned=[after], direct=[]), schedule)["learned"],
                         [[after[0], before[1], after[2]]])

    def test_tails(self):
        numbers = g.workload([512]*32+[768]*33+[None])
        self.assertEqual(numbers["widths"]["512"]["tail"], 0)
        self.assertEqual(numbers["widths"]["768"]["tail"], 1)
        self.assertEqual(numbers["batches"], 3)
        self.assertEqual(numbers["unsupported"], 1)
        self.assertEqual(numbers["frames"], 32*128+33*192)
        self.assertEqual(numbers["full_columns"], 32*512+64*768)

    def test_reject_geometry_drift(self):
        first = crop(128, 48)
        for bad in (dict(first, ordinal=0), dict(first, natural=100), dict(first, bucket=768),
                    dict(first, actual_box_r=[1, 0, 128, 48])):
            with self.assertRaises(ValueError):
                g.decisions([page([first], [bad])])
        with self.assertRaises(ValueError):
            g.decisions([page([], [first])])

    def test_no_transcript_inputs(self):
        a, b = crop(490, 48), crop(510, 48)
        result = g.decisions([page([a], [b])])
        a.update(text="wrong", score=-1)
        b.update(text="correct", score=1.)
        self.assertEqual(result, g.decisions([page([a], [b])]))


if __name__ == "__main__":
    unittest.main()
