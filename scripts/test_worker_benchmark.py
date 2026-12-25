"""Tiny synthetic checks for the CPU worker benchmark."""

import contextlib
import io
import json
import unittest
from unittest.mock import patch


class WorkerBenchmarkTests(unittest.TestCase):
    def test_cli_serial_and_two_workers_have_parity(self):
        from . import worker_benchmark as benchmark

        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), patch.object(
            benchmark, "io_counters", return_value=None,
        ):
            status = benchmark.main([
                "--worker-cap", "2", "--workers", "2",
                "--items", "4", "--rounds", "2",
            ])
        report = json.loads(stdout.getvalue())
        self.assertEqual(status, 0)
        self.assertEqual([row["workers"] for row in report["runs"]], [1, 2])
        for row in report["runs"]:
            self.assertEqual(row["completed"], 4)
            self.assertTrue(row["parity"])
            self.assertGreater(row["items_per_second"], 0)
            self.assertGreater(row["p95_seconds"], 0)
            for key in ("peak_worker_rss_bytes", "io_wait_fraction"):
                self.assertIn(key, row)

    def test_cap_rejected_before_measurement(self):
        from . import worker_benchmark as benchmark

        with patch.object(benchmark, "measure") as measure:
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    benchmark.main(["--worker-cap", "2", "--workers", "3"])
            self.assertEqual(error.exception.code, 2)
            measure.assert_not_called()

    def test_sweep_stops_before_next_measurement(self):
        from . import worker_benchmark as benchmark

        for rate, io_wait, output, reason in [
            (104, None, ("a",), "plateau"),
            (90, None, ("a",), "contention"),
            (120, 0.25, ("a",), "contention"),
            (120, None, ("b",), "parity_failure"),
            (120, None, (), "parity_failure"),
        ]:
            with self.subTest(reason=reason, rate=rate, output=output):
                with patch.object(benchmark, "measure", side_effect=[
                    ({"items_per_second": 100, "io_wait_fraction": None}, ("a",)),
                    ({"items_per_second": rate, "io_wait_fraction": io_wait}, output),
                ]) as measure:
                    report = benchmark.sweep([1, 2, 3], 1, 1)
                self.assertEqual(report["stop_reason"], reason)
                self.assertEqual(measure.call_count, 2)
                self.assertEqual(report["runs"][-1]["parity"], reason != "parity_failure")

    def test_nearest_rank_p95(self):
        from . import worker_benchmark as benchmark

        self.assertEqual(benchmark.p95(range(20, 0, -1)), 19)

    def test_io_wait_requires_valid_counter_deltas(self):
        from . import worker_benchmark as benchmark

        self.assertAlmostEqual(benchmark.io_wait_fraction((100, 5), (120, 9)), 0.2)
        for before, after in [(None, (100, 5)), ((100, 5), (100, 5)),
                              ((100, 5), (120, 4))]:
            self.assertIsNone(benchmark.io_wait_fraction(before, after))
