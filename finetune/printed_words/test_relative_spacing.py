"""Synthetic CPU-only checks. No archived examples or model dependencies."""
from hashlib import sha256
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from relative_spacing import route, route_batch
import spacing_dev as dev


class Routing(unittest.TestCase):
    def test_no_candidates_and_blank(self):
        self.assertEqual(route([], [], [], []), [])
        self.assertEqual(route([2, 1, 12, 11], [], [], []), [])
        self.assertEqual(route((1, 2, 20, 8), [(3, 4)], [-5.], [-1.]), [-5.])

    def test_retain_parent_and_protect_wide_spaces(self):
        extent = (0, 0, 120, 10)
        gaps = [(30, 33), (70, 72)]
        self.assertEqual(route(extent, gaps, [-0., -1.], [-2., 20.]), [-0., -1.])
        self.assertEqual(route(extent, [(30, 32), (70, 72)], [0., -1.], [-1., 0.]), [0., 0.])

    def test_width_and_margin_ties(self):
        # A width of two passes the absolute bound and fails the local 3/5 bound.
        extent = (0, 0, 160, 10)
        gaps = [(40, 42), (100, 104)]
        self.assertEqual(route(extent, gaps, [-2., -3.], [5.99, 1.]), [-2., 1.])
        self.assertEqual(route(extent, gaps, [-2., -3.], [6., 1.]), [6., 1.])
        self.assertEqual(route((0, 0, 200, 20), [(50, 51)], [-1.], [5.99]), [-1.])
        # Two heights of ink instead of 2.5 leaves a three-unit cost.
        self.assertEqual(route(extent, [(20, 22)], [-1.], [3.]), [3.])
        self.assertEqual(route(extent, [(20, 22)], [-1.], [2.99]), [-1.])

    def test_competing_short_fragments(self):
        extent = (0, 0, 100, 10)
        gaps = [(30, 32), (42, 44)]
        self.assertEqual(route(extent, gaps, [-1., -2.], [5., 8.]), [-1., 8.])
        self.assertEqual(route(extent, gaps, [-1., -2.], [8., 8.]), [-1., -2.])
        self.assertEqual(route(extent, gaps, [-1., -2.], [9., 9.]), [9., 9.])

    def test_local_scope_and_chunk_order(self):
        gaps = [(30, 33)] + [(i, i+2) for i in range(60, 181, 30)]
        parent, narrow = [0.] + [-1.] * 5, [2.] * 6
        line = SimpleNamespace(extent=(0, 0, 250, 10), gaps=gaps)
        blank = SimpleNamespace(extent=(), gaps=[])
        # A single long line crosses a 1,024-gap inference chunk.
        long = SimpleNamespace(extent=(0, 0, 30*1031, 10),
                               gaps=[(30*i, 30*i+2) for i in range(1, 1031)])
        out = route_batch([blank, long, line], [-1.]*1030 + parent, [0.]*1030 + narrow)
        self.assertEqual(out, [0.]*1030 + [0., -1., -1., -1., -1., 2.])
        self.assertEqual(parent, [0.] + [-1.] * 5)

    def test_scale_reflection_and_source(self):
        rng = random.Random(217)
        for _ in range(150):
            h = rng.randrange(8, 33)
            end = rng.randrange(1, 60)
            gaps = []
            for j in range(rng.randrange(60)):
                gaps.append((end, end + rng.randrange(1, 10)))
                end = gaps[-1][1] + rng.randrange(1, 90)
            broad = [rng.randint(-10, 3) for gap in gaps]
            narrow = [rng.randint(-10, 24) for gap in gaps]
            out = route((0, 0, end, h), gaps, broad, narrow)
            reverse = [(end-b, end-a) for a, b in reversed(gaps)]
            self.assertEqual(route((0, 0, end, h), reverse, broad[::-1], narrow[::-1]), out[::-1])
            scaled = [(3*a+5, 3*b+5) for a, b in gaps]
            self.assertEqual(route((5, 2, 3*end+5, 3*h+2), scaled, broad, narrow), out)
            for a, b, c in zip(broad, narrow, out, strict=True):
                self.assertIn(c, (a, b))
                if a >= 0 or b < 0:
                    self.assertEqual(c, a)

    def test_bad_geometry_or_counts(self):
        extent = (0, 0, 20, 10)
        for gaps in [[(0, 3)], [(14, 20)], [(3, 2)], [(3, 4), (4, 7)],
                     [(8, 10), (2, 4)], [(1., 3)], [(True, 3)]]:
            with self.assertRaises(ValueError):
                route(extent, gaps, [1.]*len(gaps), [1.]*len(gaps))
        for bad in [True, float("inf"), float("-inf"), float("nan")]:
            with self.assertRaises(ValueError):
                route(extent, [(3, 4)], [-1.], [bad])
        with self.assertRaises(ValueError):
            route((), [(1, 3)], [0.], [0.])
        with self.assertRaises(ValueError):
            route_batch([], [0.], [1.])
        with self.assertRaises(ValueError):
            route_batch([], [], [1.])
        with self.assertRaises(ValueError):
            route_batch([SimpleNamespace(extent=extent, gaps=[(4, 5)])], [], [])


class Replay(unittest.TestCase):
    def test_midpoints_blanks_and_missing_ink(self):
        line = SimpleNamespace(extent=(0, 0, 60, 10), gaps=[(12, 14), (30, 33)])
        boxes = [(0, 0, 28, 10), (32, 0, 60, 10)]
        self.assertEqual(dev.counts(boxes, line, [-1., 0.])["partition"], 1)
        bad = dev.counts(boxes, line, [0., -1.])
        self.assertEqual((bad["extra_cuts"], bad["missed_cuts"], bad["partition"]), (1, 1, 0))
        boxes[0], boxes[1] = (0, 0, 30, 10), (36, 0, 60, 10)
        self.assertEqual(dev.counts(boxes, line, [-1., 0.])["possible"], 0)
        self.assertEqual(dev.counts([], line, [-1., -1.])["partition"], 0)
        blank = SimpleNamespace(extent=(), gaps=[])
        self.assertEqual(dev.counts([], blank, [])["partition"], 1)
        self.assertEqual(dev.counts(boxes[:1], blank, [])["partition"], 0)

    def test_matched_geometry(self):
        item = dict(id="a", img="a.png", width=80, height=20, image_sha256="a")
        obs = dict(item, extent=[1, 2, 70, 15], contrast=90, gaps=[[35, 37, 0.]],
                   words=[dict(box=[1, 3, 35, 15]), dict(box=[37, 2, 70, 14])])
        self.assertEqual(dev.geometry(item, [obs]*3).narrow, [0.])
        for change in (dict(id="b"), dict(contrast=91), dict(gaps=[[35, 37, -1.]]),
                       dict(gaps=[[36, 37, 1.]]), dict(words=[]), dict(extent=[])):
            with self.assertRaises(ValueError):
                dev.geometry(item, [obs, obs, dict(obs, **change)])

    def test_pin_guard(self):
        with TemporaryDirectory() as name:
            file = Path(name) / "summary.json"
            file.write_bytes(b"{}")
            pin = sha256(b"{}").hexdigest()
            self.assertEqual(dev.checked(file, pin), b"{}")
            link = file.with_name("linked")
            link.symlink_to(file)
            with self.assertRaises(ValueError):
                dev.checked(link, pin)
            file.write_bytes(b"{}\n")
            with self.assertRaises(ValueError):
                dev.checked(file, pin)


if __name__ == "__main__":
    unittest.main()
