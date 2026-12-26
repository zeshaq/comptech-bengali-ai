import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from . import issue_batch as q


class Batch(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory()))
        self.plan=dict(schema=1, until=2000, pins={"36":"a"*64,"28":"b"*64}, revision="c"*40)
        self.jobs=[]
        self.now=10
        self.calls=0

    def sleep(self,n):
        self.now+=n

    def run_batch(self, action=None, fetch=None):
        return q.run(self.root,self.plan,fetch or (lambda:self.plan["pins"]),
                     action or self.job,lambda:self.now,self.sleep)

    def job(self,number):
        self.jobs.append(number)
        return {"success":True}

    def test_resume(self):
        self.assertEqual(self.run_batch()["status"],"done")
        self.run_batch()
        self.assertEqual(self.jobs,[36,28])
        self.assertEqual(self.now,40)

    def test_changed(self):
        result=self.run_batch(fetch=lambda:{"36":"a"*64})
        self.assertEqual(result["status"],"incomplete")
        self.assertEqual(self.jobs,[36])

    def test_retry(self):
        def act(n):
            self.calls+=1
            if self.calls==1:
                raise q.Transient()
            return self.job(n)
        self.assertEqual(self.run_batch(act)["status"],"done")
        self.assertEqual(self.now,85)

    def test_quota(self):
        def quota(n):
            raise q.Quota()
        self.assertEqual(self.run_batch(quota)["status"],"quota")
        self.assertEqual(self.run_batch()["status"],"quota")
        self.assertFalse(self.jobs)

    def test_reject_new_issue(self):
        self.plan["pins"]["51"]="b"*64
        with self.assertRaises(ValueError):
            self.run_batch()

    def test_stop(self):
        (self.root/"STOP").touch()
        self.assertEqual(self.run_batch()["status"],"stopped")
        self.assertFalse(self.jobs)

    def test_corrupt_result(self):
        self.run_batch()
        (self.root/"36.json").write_text("{}")
        with self.assertRaises(ValueError):
            self.run_batch()

    def test_missing_dependency(self):
        self.plan["pins"]={"45":"f"*64}
        self.assertEqual(self.run_batch()["blocked"], {"45":"prerequisite"})
        self.assertEqual(self.jobs,[])

    def test_restart_after_receipt(self):
        def crash(_):
            raise InterruptedError
        with self.assertRaises(InterruptedError):
            q.run(self.root,self.plan,lambda:self.plan["pins"],self.job,lambda:self.now,crash)
        self.assertEqual(self.run_batch()["status"],"done")
        self.assertEqual(self.jobs,[36,28])

    def test_cutoff(self):
        self.plan["until"]=20
        self.assertEqual(self.run_batch()["status"],"expired")
        self.assertEqual(self.jobs,[36])
