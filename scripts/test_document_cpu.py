import unittest
from . import document_cpu as cpu


class Decode(unittest.TestCase):
    def test_filters(self):
        # Second row [10, 20] above [5, 12].
        for method, raw in enumerate(((10,20), (10,10), (5,8), (8,9), (5,8))):
            self.assertEqual(cpu.unfilter(method, bytes(raw), bytes([5,12])), bytes([10,20]))

    def test_paeth_and_errors(self):
        self.assertEqual(cpu.paeth(100, 40, 99), 40)
        self.assertEqual(cpu.paeth(40, 100, 99), 40)
        self.assertEqual(cpu.paeth(30, 50, 40), 40)
        with self.assertRaises(ValueError):
            cpu.unfilter(5, b'x', b'x')
