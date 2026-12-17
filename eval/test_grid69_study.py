"""Check mapping and integrity without model output or access to source images."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import unittest

import grid69_study as s


class TestGridTransfer(unittest.TestCase):
    def test_order(self):
        self.assertEqual(s.ORDER[0],"syllable-27")
        self.assertEqual(len(set(s.ORDER)),10)
        self.assertEqual(tuple(x.rsplit("-",1)[0] for x in s.ORDER[1::3]),s.ARMS)
        self.assertTrue(all(x.endswith(str(1217+i//3)) for i,x in enumerate(s.ORDER[1:])))

    def test_single_write(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"proof.json"
            obj = {"x":123}
            sha = s.write_once(path,obj)
            with self.assertRaises(FileExistsError):
                s.write_once(path,{"x":1})
            self.assertEqual(s.checked(path,sha),s.grid.encode(obj))

    def test_duplicate_boxes_project_separately(self):
        sample = [{"id":"a","words":[dict(text="০",box=[0,1,4,5])]}]
        route = dict(inverse=[[1,0,7],[0,1,2]],crops=[
            dict(eligible=True,id="a",box_r=[x,0,x+8,8]) for x in (0,9)])
        runs = s.lift([dict(routes=dict(closed=route))],[dict(extent=[0,1,4,5])],sample)
        left,right = runs[0]["lines"]["closed"]
        self.assertEqual((left["text"],right["text"]),("০","০"))
        self.assertEqual(left["words"][0]["quad"][0],[7,3])
        self.assertEqual(right["words"][0]["quad"][0],[16,3])
        self.assertEqual((left["crop"],right["crop"]),(0,1))

    @unittest.skipUnless(os.environ.get("GRID69_LAB"), "requires prior private lab evidence")
    def test_baseline(self):
        lab = Path(os.environ["GRID69_LAB"])
        cfg = s.plan(lab)
        records,items,parent = s.reference(lab)
        expected = s.read(lab/"grid69/models.lock")
        self.assertEqual(expected,s.grid.encode(cfg))
        self.assertEqual(len(items),1357)
        self.assertEqual(len(records),192)
        lines = s.lift(records,parent,parent)
        self.assertEqual(sum(len(x["lines"]["closed"]) for x in lines if x["page"]["table"]),1312)


if __name__ == "__main__":
    unittest.main()
