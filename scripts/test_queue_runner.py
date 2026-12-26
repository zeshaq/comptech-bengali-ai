from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import queue_runner as q


class Queue(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.clock = 100
        self.calls = []
        self.waits = []

    def sleep(self, delay):
        self.waits.append(delay)
        self.clock += delay

    def launch(self, slot):
        self.calls.append(slot)
        (self.root/f"{slot+1:02d}-report.md").write_text("verified")
        return 0

    def drain(self, launch=None, deadline=500):
        return q.drain(self.root, deadline, launch or self.launch, lambda: self.clock, self.sleep)

    def test_order_cooldown_and_exhaustion(self):
        self.assertEqual(self.drain(), "done")
        self.assertEqual(self.drain(), "done")
        self.assertEqual(self.calls, [5, 6, 7, 8])
        self.assertEqual(self.waits, [30, 30, 30])

    def test_restart_observes_cooldown(self):
        def crash(delay):
            raise InterruptedError
        with self.assertRaises(InterruptedError):
            q.drain(self.root, 500, self.launch, lambda: self.clock, crash)
        self.clock += 12
        self.assertEqual(self.drain(), "done")
        self.assertEqual(self.waits, [18, 30, 30])
        self.assertEqual(self.calls, [5, 6, 7, 8])

    def test_retry_then_continue(self):
        def transient(slot):
            if not self.calls:
                self.calls.append(slot)
                return 1
            return self.launch(slot)
        self.assertEqual(self.drain(transient), "done")
        self.assertEqual(self.calls, [5, 5, 6, 7, 8])
        self.assertEqual(self.waits[0], 45)

    def test_quota_persists(self):
        def blocked(slot):
            (self.root/"06-session.log").write_text("ERROR: You’ve hit your usage limit.")
            return 1
        self.assertEqual(self.drain(blocked), "quota")
        self.assertEqual(self.drain(), "quota")
        self.assertEqual(self.calls, [])

    def test_deadline(self):
        self.assertEqual(self.drain(deadline=110), "expired")
        self.assertEqual(self.drain(), "expired")
        self.assertEqual(self.calls, [5])

    def test_stop(self):
        (self.root/"STOP").touch()
        self.assertEqual(self.drain(), "stopped")
        self.assertEqual(self.calls, [])

    def test_no_retry_on_unknown_spend(self):
        def interrupted(slot):
            if slot == 5:
                self.calls.append(slot)
                (self.root/"06-session.log").write_text("=== worker attempt ===\ninterrupted")
                return 1
            return self.launch(slot)
        self.assertEqual(self.drain(interrupted), "incomplete")
        self.assertEqual(self.calls, [5,6,7,8])

    def test_permanent_failure_bounded(self):
        def faulty(slot):
            if slot == 5:
                self.calls.append(slot)
                return 1
            return self.launch(slot)
        self.assertEqual(self.drain(faulty), "incomplete")
        self.assertEqual(self.drain(), "incomplete")
        self.assertEqual(self.calls, [5,5,6,7,8])

    def test_no_duplicate_after_publish_interruption(self):
        def interrupted(slot):
            self.launch(slot)
            raise InterruptedError
        with self.assertRaises(InterruptedError):
            self.drain(interrupted)
        self.assertEqual(self.drain(), "done")
        self.assertEqual(self.calls, [5,6,7,8])

    def test_blocked_dependency_has_no_retry(self):
        def blocked(slot):
            if slot == 5:
                self.calls.append(slot)
                return 0
            return self.launch(slot)
        self.assertEqual(self.drain(blocked), "incomplete")
        self.assertEqual(self.calls, [5,6,7,8])

    def test_exhausted_budget_blocks_only_retry(self):
        def at_limit(slot):
            if slot == 5:
                self.calls.append(slot)
                (self.root/"06-session.log").write_text(
                    "=== worker attempt ===\nmodel: gpt-6.2-sol\nreasoning effort: low\n"
                    "session id: fixture\ntokens used\n3,000\n")
                return 1
            return self.launch(slot)
        self.assertEqual(self.drain(at_limit), "incomplete")
        self.assertEqual(self.calls, [5, 6, 7, 8])
        self.assertEqual(self.waits, [30, 30, 30])
