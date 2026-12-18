"""Invented anonymous buckets and CPU observations. Never load a previous reading."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

READY = find_spec("numpy") is not None
if READY:
    from eval import bong_observe88 as b, test_bong_observe76 as fixtures


@unittest.skipUnless(READY, "Use the image environment")
class Transfer(unittest.TestCase):
    def setUp(self):
        # Reuse the invented 76 batch generator with only this verifier and root.
        self.enterContext(patch.object(fixtures, "b", b))
        self.case = case = fixtures.Observer()
        case.lab = Path(self.enterContext(TemporaryDirectory()))
        case.root = case.lab/"bong88"
        case.images, case.emissions = case.root/"inputs", case.root/"emissions"
        for path in (case.root, case.images, case.emissions):
            path.mkdir(mode=0o700)
        case.sizes = {512:2,1280:1,1536:1}

    def test_derivation(self):
        dest = self.case.lab/"emit_rows88.py"
        self.assertEqual(b.observer(dest), b.OBSERVER)
        source = (b.base.study.CODE/"emit_rows74.py").read_bytes()
        self.assertEqual(dest.read_bytes(), source.replace(b"MAX_ROWS = 2500", b"MAX_ROWS = 6195"))
        self.assertEqual(dest.stat().st_mode & 0o777, 0o600)
        for path in (dest, self.case.lab/"emit_rows79.py"):
            with self.assertRaises(ValueError):
                b.observer(path)

    def test_limit(self):
        def inventory(n):
            bucket = dict(width=1536, n=n, sha256=fixtures.pin("images"))
            return fixtures.compact(dict(version="hand-rows74-blind-v1", n=n, buckets=[bucket]))
        self.assertEqual(b._sizes(inventory(6195))[0], {1536:6195})
        for n in (6196, -1, 0, True, 1.0):
            with self.assertRaises(ValueError):
                b._sizes(inventory(n))

    def test_rasters(self):
        self.case.test_invented_rasters_and_permissions()

    def test_chronology(self):
        self.case.test_tags_replay_seals_and_chronology()

    def test_mutations(self):
        self.case.test_rehashed_semantic_changes()

    def test_wide_tail_and_raw_ids(self):
        self.case.test_synthetic_reference_and_trace_evidence()

    def test_different_observer_and_input_lock(self):
        case = self.case
        case._observations()
        with patch.object(b, "_history", return_value=(case.lock,case.zero)):
            hosts = [b.digest(case.emissions/(t+".hashes")) for t in b.TAGS]
            with self.assertRaises(ValueError):
                b.freeze(case.lab,case.pin,hosts[::-1])
            self.assertFalse((case.root/"emissions.lock").exists())
            proof = b.freeze(case.lab,case.pin,hosts)
            self.assertEqual(b._sealed(case.lab,case.pin,proof)[2], case.sizes)
            for a,c in ((fixtures.pin("incorrect"),proof), (case.pin, fixtures.pin("other"))):
                with self.assertRaises(ValueError):
                    b._sealed(case.lab, a, c)
            with patch.object(b, "OBSERVER", b.locked.OBSERVER):
                with self.assertRaises(ValueError):
                    case._runs()
            self.assertFalse((case.root/"both").exists())


if __name__ == "__main__":
    unittest.main()
