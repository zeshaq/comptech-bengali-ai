from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from . import worker_monitor as m


class Monitor(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.state = dict(status="running", attempts={"5":1}, skipped=[], running=5)
        self.jobs = [dict(issue=k, status="saved" if i < 5 else "pending",
                          attempts=[], tokens=None) for i,k in enumerate(m.ISSUES)]
        self.jobs[0].update(attempts=[{},{}], tokens=123, head="private marker")
        self.service = dict(ActiveState="active", MemoryCurrent="2097152", NRestarts="0")

    def snapshot(self):
        (self.root/"queue-state.json").write_text(json.dumps(self.state))
        (self.root/"CURRENT-STATE.json").write_text(json.dumps(dict(
            schema=1,jobs=self.jobs,known_tokens=123)))
        return m.snapshot(self.root, self.service)

    def test_running(self):
        data = self.snapshot()
        self.assertEqual((data["active"],data["waiting"],data["retries"]), (1,3,1))
        self.assertEqual(data["memory"], 2)
        self.assertNotIn("private marker", str(data))

    def test_interrupted_and_quota(self):
        self.service["ActiveState"]="inactive"
        self.assertEqual(self.snapshot()["status"], "Interrupted")
        self.state.update(status="quota")
        self.assertEqual(self.snapshot()["status"], "Quota pause")
        self.assertEqual(self.snapshot()["active"], 0)

    def test_closed(self):
        self.state.update(status="done")
        with self.assertRaises(ValueError):
            self.snapshot()
        for row in self.jobs:
            row["status"]="saved"
        self.service["ActiveState"]="inactive"
        self.assertEqual(self.snapshot()["waiting"], 0)
        self.jobs[-1]["issue"]="private"
        with self.assertRaises(ValueError):
            self.snapshot()

    def test_atomic_page(self):
        self.snapshot()
        page=self.root/"dashboard.html"
        m.refresh(self.root, page, self.service)
        self.assertIn("Worker queue", page.read_text())
        (self.root/"queue-state.json").write_text("bad private data")
        m.refresh(self.root, page, self.service)
        self.assertIn("Unavailable", page.read_text())
        self.assertNotIn("private data", page.read_text())
        self.assertIn("Selector 01", page.read_text())

    def test_failed_service_and_unknown_usage(self):
        self.service["ActiveState"]="failed"
        data=self.snapshot()
        self.assertEqual(data["status"], "Failed")
        self.assertEqual(data["failed"], 0)
        self.assertIn("Unknown", m.section(data, "now"))
        self.assertNotIn("private marker",m.section(data, "now"))

    def test_batch_validation(self):
        from .issue_batch import digest
        plan=dict(pins={"36":"hash"})
        receipt=dict(issue=36,plan=digest(plan),result={"private":"no"})
        state=dict(status="done",current=0,done={"36":digest(receipt)},blocked={},attempts={"36":1},
                   plan=digest(plan))
        for name,r in (("approved",plan),("36",receipt),("state",state)):
            (self.root/(name+".json")).write_text(json.dumps(r))
        panel=m.batch_panel(self.root)
        self.assertIn("1 of 1",panel)
        self.assertNotIn("private",panel)
        (self.root/"36.json").write_text("{}")
        with self.assertRaises(ValueError):
            m.batch_panel(self.root)

    def test_panel_rejects_mismatched_results(self):
        from .issue_batch import digest
        plan=dict(pins={"43":"hash"})
        receipt=dict(issue=43,plan=digest(plan),result={"muse":{"chars":1,"words":1,"numbers":0}})
        state=dict(status="done",current=0,done={"43":digest(receipt)},blocked={},attempts={"43":1},
                   plan=digest(plan))
        for name,r in (("approved",plan),("43",receipt),("state",state)):
            (self.root/(name+".json")).write_text(json.dumps(r))
        with self.assertRaises(ValueError):
            m.batch_panel(self.root)
