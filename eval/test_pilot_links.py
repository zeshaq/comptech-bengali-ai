"""Original-page matching vs auxiliary risk links with exact coordinates."""
from fractions import Fraction
import random
import unittest

if __package__:
    from . import pilot_geometry as geometry
else:
    import pilot_geometry as geometry


def box(x, y, w, h):
    return [(x,y), (x+w,y), (x+w,y+h), (x,y+h)]


class RiskOnly(unittest.TestCase):
    def test_fragment(self):
        a = [box(0,0,20,20)]
        first = box(0,0,10,20)
        second = box(10,0,10,20)
        third = box(18,0,4,4)
        outside = box(Fraction(181,10),0,4,4)
        pairs, links = geometry.match_and_links(a, [first, second, third, outside], 24, 32)
        self.assertEqual(tuple(pairs), ((0,0),))
        self.assertEqual(links, ((0,0), (1,0), (2,0)))

    def test_rectangles(self):
        rng = random.Random(7201)
        for _ in range(100):
            a, b = [[(rng.randrange(30), rng.randrange(20), rng.randrange(1,24), rng.randrange(1,16))
                     for _ in range(rng.randrange(12))] for _ in range(2)]
            inputs = [[box(*coords) for coords in side] for side in (a, b)]
            primary, links = geometry.match_and_links(*inputs, 64, 48)
            self.assertEqual(primary, geometry.match(*inputs, 64, 48))
            expected = []
            for j, (x,y,w,h) in enumerate(b):
                for i, (u,v,s,t) in enumerate(a):
                    area = max(0,min(x+w,u+s)-max(x,u))*max(0,min(y+h,v+t)-max(y,v))
                    if 2*area >= min(w*h,s*t):
                        expected.append((j,i))
            self.assertEqual(links, tuple(expected))

    def test_triangle(self):
        diamond = [(12,0), (24,12), (12,24), (0,12)]
        left = box(0,0,12,24)
        small = box(6,6,3,2)
        matches, links = geometry.match_and_links([diamond], [left, small], 24, 24)
        self.assertFalse(matches)
        self.assertEqual(links, ((0,0), (1,0)))
