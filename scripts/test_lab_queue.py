"""CPU-only reservation and recovery drills with synthetic slots."""
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from .lab_queue import Simulation


class ReservationDrills(unittest.TestCase):
    def setUp(self):
        self.lab = Path(self.enterContext(TemporaryDirectory()))
        self.probe = Mock()
        self.queue = Simulation(self.lab, {"GPU-0", "GPU-1"}, self.probe, capacity=2)

    def test_inventory_and_backpressure(self):
        self.queue.submit("inventory")
        with self.queue.next_job() as name:
            self.assertEqual(name, "inventory")
            self.queue.submit("B")
            self.queue.submit("C")
            with self.assertRaises(BufferError):
                self.queue.submit("D")
            self.queue.cancel("B")
            self.queue.submit("D")
        for expected in ("C", "D"):
            with self.queue.next_job() as name:
                self.assertEqual(name, expected)
        self.assertEqual(self.queue.states["B"], "cancelled")
        self.assertEqual(list(self.lab.iterdir()), [])
        self.probe.assert_not_called()

    def assert_free(self, *devices):
        for device in devices:
            with (self.lab / (device + ".lock")).open("a") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_conflict_unwinds_partial_claim(self):
        self.queue.submit("pair", ("GPU-1", "GPU-0"))
        with (self.lab / "GPU-1.lock").open("a") as holder:
            fcntl.flock(holder, fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError), self.queue.next_job():
                self.fail("conflict launched a worker")
            self.assert_free("GPU-0")
            self.probe.assert_not_called()
        self.assertEqual(self.queue.states["pair"], "rejected")

    def test_busy_or_stale_slot(self):
        self.probe.side_effect = [None, RuntimeError("busy")]
        self.queue.submit("pair", ("GPU-0", "GPU-1"))
        with self.assertRaisesRegex(RuntimeError, "busy"), self.queue.next_job():
            self.fail("busy slot")
        self.assert_free("GPU-0", "GPU-1")
        marker = self.lab / "GPU-1.lock"
        marker.write_text("unresolved")
        self.queue.submit("stale", ("GPU-0", "GPU-1"))
        with self.assertRaises(RuntimeError), self.queue.next_job():
            self.fail("stale slot")
        self.assert_free("GPU-0", "GPU-1")
        self.assertEqual(marker.read_text(), "unresolved")

    def test_cancel_keeps_locks_until_exit(self):
        self.queue.submit("pair", ("GPU-0", "GPU-1"))
        with self.queue.next_job():
            self.queue.cancel("pair")
            for device in ("GPU-0", "GPU-1"):
                with self.assertRaises(BlockingIOError):
                    self.assert_free(device)
        self.assert_free("GPU-0", "GPU-1")
        self.assertEqual(self.queue.states["pair"], "cancelled")

    def test_worker_failure_and_invalid_requests(self):
        for devices in (("GPU-1", "GPU-1"), ("GPU-2",)):
            with self.assertRaises(ValueError):
                self.queue.submit("bad", devices)
        self.queue.submit("pair", ("GPU-0", "GPU-1"))
        with self.assertRaises(ChildProcessError), self.queue.next_job():
            raise ChildProcessError()
        self.assert_free("GPU-0", "GPU-1")
        self.assertEqual(self.queue.states["pair"], "failed")
        with self.assertRaises(ValueError):
            self.queue.submit("pair")
