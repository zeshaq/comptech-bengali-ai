from hashlib import sha256
import unittest

from print_tracking_study import alias


class OpaqueTest(unittest.TestCase):
    def test_check_both_halves_and_union(self):
        pair = ["০১২", "3045"]
        def audit(token):
            return alias(pair, {sha256(token.encode("ascii")).hexdigest()}, range(256))
        self.assertFalse(audit("678"))
        self.assertTrue(audit("0012"))
        self.assertTrue(audit("3045".zfill(24)))
        self.assertFalse(audit("3045".zfill(25)))
        for v in ("012", "12", "3045", "0123045", "123045", "00123045"):
            with self.assertRaises(ValueError):
                audit(v)
        with self.assertRaises(ValueError):
            alias(pair, set(), range(0))
