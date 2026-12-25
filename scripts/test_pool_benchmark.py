import unittest
from . import pool_benchmark as pool
from .worker_benchmark import measure


class Pool(unittest.TestCase):
    def test_shards_match_serial(self):
        full = measure(1, 16, 2)[1]
        parts = [measure(1, n, 2, start)[1] for _, n, start in pool.layout(16, 16)]
        self.assertEqual(full, parts[0] + parts[1])
        self.assertEqual(pool.layout(64, 80), [(40, 50, 0), (24, 30, 50)])

    def test_stop(self):
        self.assertEqual(pool.stop(False, 0, 100, 50), "parity")
        self.assertEqual(pool.stop(True, .2, 100, 50), "contention")
        self.assertEqual(pool.stop(True, 0, 104, 100), "plateau")
        self.assertIsNone(pool.stop(True, 0, 106, 100))
