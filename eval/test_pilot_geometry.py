"""Invented geometry only, with an independent vertex and assignment oracle."""
from decimal import Decimal
from fractions import Fraction as F
from itertools import product
from random import Random
from unittest import TestCase, main

if __package__:
    from . import pilot_geometry as g
else:
    import pilot_geometry as g


def box(l, t, r, b):
    return [(l, t), (r, t), (r, b), (l, b)]


def brute(edges):
    """Enumerate every partial injection independently of flow or graph structure."""
    best = (0, F(), ())
    rows = sorted(edges)

    def visit(j, used, pairs, total):
        nonlocal best
        if j == len(rows):
            best = min(best, (-len(pairs), -total, pairs))
            return
        visit(j+1, used, pairs, total)
        row = rows[j]
        for i, value in edges[row].items():
            if i not in used:
                visit(j+1, used | {i}, pairs+((row, i),), total+value)

    visit(0, set(), (), F())
    return best[2]


def det(p, q, r):
    return sum(a[0]*(b[1]-c[1]) for a, b, c in ((p, q, r), (q, r, p), (r, p, q)))


def hull(points):
    def chain(ordered):
        result = []
        for p in ordered:
            while len(result) >= 2 and det(result[-2], result[-1], p) <= 0:
                result.pop()
            result.append(p)
        return result[:-1]

    xy = sorted(set(points))
    return chain(xy)+chain(reversed(xy))


def overlap(a, b):
    """Intersect via contained corners plus all segment crossings, then triangulate."""
    def edges(s):
        return list(zip(s, s[1:]+s[:1]))

    def inside(p, s):
        return all(det(x, y, p) >= 0 for x, y in edges(s))

    def area2(s):
        return sum(det(s[0], s[j-1], s[j]) for j in range(2, len(s)))

    vertices = [p for p in a if inside(p, b)] + [p for p in b if inside(p, a)]
    for (p, q), (r, s) in product(edges(a), edges(b)):
        u, v = det(p, q, r), det(p, q, s)
        if u*v < 0 and det(r, s, p)*det(r, s, q) < 0:
            vertices.append(tuple(F(u*y-v*x, u-v) for x, y in zip(r, s)))
    shared = area2(hull(vertices))
    return F(shared, area2(a)+area2(b)-shared)


class Geometry(TestCase):
    def test_exact_edges_and_rotations(self):
        a = box(0, 0, 4, 4)
        b = [(0, 2), (2, 0), (4, 2), (2, 4)]
        for i in range(4):
            alt = b[i:]+b[:i]
            self.assertEqual(g.polygon(alt[::-1], 4, 4), tuple(b))
            self.assertEqual(g.iou(alt, a[::-1], 4, 4), F(1, 2))
            self.assertEqual(g.match([a], [alt], 4, 4), ((0, 0),))
        self.assertEqual(g.iou(a, box(4, 1, 5, 2), 5, 4), 0)
        self.assertEqual(g.iou(a, box(4, 4, 5, 5), 5, 5), 0)
        # Overlapping bounding boxes can still hide disjoint triangles.
        self.assertEqual(g.iou([(0, 0), (5, 0), (0, 5)], [(5, 5), (5, 1), (1, 5)], 5, 5), 0)
        self.assertEqual(g.iou([(0, 0), (5, 0), (0, 5)], [(5, 5), (5, 0), (0, 5)], 5, 5), 0)

    def test_threshold_without_epsilon(self):
        full = box(0, 0, 1, 1)
        for h in (0.5, F(1, 2), Decimal(".50")):
            self.assertEqual(g.match([full], [box(0, 0, h, 1)], 1, 1), ((0, 0),))
        almost = Decimal(".4999999999999999999999999999999999")
        self.assertEqual(g.match([full], [box(0, 0, almost, 1)], 1, 1), ())
        self.assertEqual(g.iou(full, box(0, 0, .1, 1), 1, 1), F(1, 10))
        epsilon = F(1, 10**80)
        tiny = box(0, 0, epsilon, epsilon)
        self.assertEqual(g.iou(tiny, tiny, 1, 1), 1)
        self.assertEqual(g.match([full], [box(0, 0, .5, 1), box(0, 0, F(1, 2)+epsilon, 1)], 1, 1), ((1, 0),))

    def test_strict_validation_on_unassigned_and_blank(self):
        q = box(0, 0, 2, 2)
        for bad in ([], [q[0], q[1]], q+[q[0]], q+[(0, 1)], [(0, 1), (1, 1), (2, 1)],
                    [q[0], q[2], q[1], q[3]], [(0, 0), (4, 0), (2, 1), (4, 4), (0, 4)],
                    [(2, 0), (3, 4), (0, 1), (4, 1), (1, 4)],  # self-crossing with equal turn signs
                    [*q[:3], q[2], q[3]], [(1, 2, 3), *q], {"text":"", "polygon":q}, None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    g.match([], [bad], 4, 4)
                with self.assertRaises(ValueError):
                    g.match([bad], [], 4, 4)
                with self.assertRaises(ValueError):
                    g.match([q], [q, bad], 4, 4)
        for v in (True, "1", -1, 5, float("nan"), float("-inf"), Decimal("Infinity"),
                  Decimal("sNaN"), Decimal("4.0000000000000000001")):
            with self.assertRaises(ValueError):
                g.match([q], [q, box(0, 0, v, 1)], 4, 4)
        for w in (True, 0, None, 1., -3):
            with self.assertRaises(ValueError):
                g.match([], [], w, 2)
        with self.assertRaises(ValueError):
            g.match({}, [], 1, 1)
        for left, right in (([], []), ([q], []), ([], [q])):
            self.assertEqual(g.match(left, right, 4, 4), ())

    def test_random_convex_against_vertex_oracle(self):
        rng = Random(471)
        for _ in range(180):
            a, b = [hull([(rng.randrange(50), rng.randrange(50)) for _ in range(10)]) for _ in range(2)]
            expected = overlap(a, b)
            self.assertEqual(g.iou(a, b, 50, 50), expected)
            self.assertEqual(g.iou(b[::-1], a, 50, 50), expected)
            self.assertEqual(g.match([a], [b], 50, 50), ((0, 0),) if expected>=F(1, 2) else ())


class Assignment(TestCase):
    def test_priorities(self):
        left, center, right = [box(x, 0, x+6, 2) for x in (0, 2, 4)]
        # The perfect center match must be displaced to recover a second word.
        self.assertEqual(g.match([center, right], [center, left], 10, 2), ((0, 1), (1, 0)))
        self.assertEqual(g.match([left, center], [center, left], 10, 2), ((0, 1), (1, 0)))
        self.assertEqual(g.match([center]*2, [center]*4, 10, 2), ((0, 0), (1, 1)))
        self.assertEqual(g.match([center]*4, [center]*2, 10, 2), ((0, 0), (1, 1)))
        high = F(3, 4)
        graph = {2:{5:high, 7:high}, 0:{5:high, 7:high+F(1, 10**90)}}
        self.assertEqual(g._assign(graph), ((0, 7), (2, 5)))

    def test_exhaustive_small_graphs(self):
        for flags in product((False, True), repeat=9):
            graph = {}
            for k, flag in enumerate(flags):
                if flag:
                    i, j = divmod(k, 3)
                    graph.setdefault(i, {})[j] = F(2+(i*j)%3, 4)
            self.assertEqual(g._assign(graph), brute(graph))

    def test_sparse_rational_graphs_and_stable_ties(self):
        rng = Random(610)
        for _ in range(300):
            rows, cols = list(range(0, rng.randrange(1, 13), 2)), list(range(2, rng.randrange(3, 15), 2))
            rng.shuffle(rows)
            rng.shuffle(cols)
            graph = {}
            for j, i in product(rows, cols):
                if rng.random() < .55:
                    graph.setdefault(j, {})[i] = rng.choice([F(1, 2), F(2, 3), F(3, 4), F(4, 5), F(1)])
            self.assertEqual(g._assign(graph), brute(graph))

    def test_combined_sweep_and_assignment(self):
        rng = Random(721)

        def tilted():
            x, y, d = rng.randrange(6), rng.randrange(6), rng.randrange(4)
            return [(x, y), (x+8, y+d), (x+7, y+d+8), (x-1, y+8)] if x else box(0, y, 8, y+9)

        for _ in range(80):
            refs = [tilted() for _ in range(4)]
            preds = [tilted() for _ in range(5)]
            edges = {}
            for j, pred in enumerate(preds):
                for i, ref in enumerate(refs):
                    w = overlap(pred, ref)
                    if w >= F(1, 2):
                        edges.setdefault(j, {})[i] = w
            self.assertEqual(g.match(refs, preds, 18, 18), brute(edges))

    def test_many_separate_regions(self):
        words = []
        for row, col in product(range(25), range(20)):
            x, y = 20*col, 12*row
            words.append([(x, y), (x+15, y+1), (x+14, y+8), (x, y+7)])
        self.assertEqual(g.match(words, words[::-1], 400, 300), tuple((i, 499-i) for i in range(500)))


if __name__ == "__main__":
    main()
