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

    def test_remote_document_arguments(self):
        import subprocess
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            def fake(cmd, input, **kwargs):
                # Run the actual streamed entry point with a tiny in-memory fixture.
                prefix = input.replace("records = manifest(root)", """
assert root == Path.home() / "dev/slice"
records = [None, None]
def prepare(root, item): return b"x"
""").replace("time.time() >= target", "False")
                return subprocess.run(cmd[cmd.index("python3"):], text=True, input=prefix,
                                      cwd=d, check=True, capture_output=True).stdout
            with patch.object(pool.subprocess, "check_output", side_effect=fake):
                r = pool.remote(("fixture", (1, 2, 0), 0, 0, "dev/slice"))
            self.assertEqual(r["results"], ["78","78"])
