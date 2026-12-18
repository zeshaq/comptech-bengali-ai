import unittest

import line_roles_b_set as fixture
import line_roles_study as study


class Trial(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(key=i, tokens=20, stopped=True, text="{}") for i in range(480)]
        self.lengths = [329,458] + [395]*478
        for i in range(2, 2+189856-sum(self.lengths)):
            self.lengths[i] += 1
        self.times = [0.25, 0.50, 0.50, 0.25]*30

    def split(self):
        return study.split(self.rows, self.lengths, self.times)

    def test_bind(self):
        rows = fixture.build()
        raw = b"".join(study.canonical(p) for p, _ in rows)
        self.assertEqual(480, len(study.run.blind(raw, study.run.PAGES)))
        with self.assertRaises(ValueError):
            study.run.blind(raw, "0"*64)
        self.assertEqual(study.run.rules()["rows"], 480)
        self.assertEqual(len(study.run.sources()), 6)

    def test_order(self):
        views, performance = self.split()
        self.assertEqual([r["key"] for r in views["precise"][:8]], list(range(4,12)))
        self.assertEqual(performance["brief"]["seconds"], 15)
        self.assertEqual(performance["precise"]["seconds"], 30)
        self.assertEqual(sum(x["input_tokens"] for x in performance.values()), 189856)

    def test_reject(self):
        for diff in (dict(key=True), dict(key=2), dict(tokens=True), dict(stopped=False),
                     dict(text=19), dict(extra=None)):
            with self.subTest(diff=diff):
                original = self.rows[1]
                self.rows[1] = {**original, **diff}
                with self.assertRaises(ValueError):
                    self.split()
                self.rows[1] = original
        self.rows[1].update(stopped=False, tokens=128)
        self.split()
        self.times[0] = float("nan")
        with self.assertRaises(ValueError):
            self.split()


if __name__ == "__main__":
    unittest.main()
