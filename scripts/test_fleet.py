import unittest
from . import fleet


class Fleet(unittest.TestCase):
    def test_safe_metrics(self):
        r = dict(cpu=4, threads=96, ram=[900,1000],disk=[100,400],
                 gpu=[[12,200,46068],[0,0,46068]], processes=1)
        self.assertEqual(fleet.validate(r), r)
        for bad in (dict(host="private"),dict(cpu=101),dict(ram=[1,0]),dict(gpu=[[1,2,0]]),
                    dict(threads=True),dict(processes=-1)):
            with self.assertRaises(ValueError):
                fleet.validate(r|bad)

    def test_missing_or_stale(self):
        self.assertIn("Unavailable", fleet.panel(dict(at=0, nodes=[{},{}]), 999))
        self.assertNotIn("private", fleet.panel(dict(at=10,nodes=[dict(host="private"),None]), 11))
