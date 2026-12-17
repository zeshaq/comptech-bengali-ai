"""Tiny invented pages isolate layout, duplication, marker, script, and cap handling."""
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

READY = all(find_spec(k) for k in ("cv2", "PIL", "numpy"))
if READY:
    from eval import bong_score76 as s


def event(key, slot=None):
    return dict(id=key, bucket=512 if slot is not None else None, slot=slot,
                unsupported=slot is None, raster_sha256="a"*64 if slot is not None else None)


def page(first, second, third):
    return dict(routes={m:dict(crops=items) for m,items in zip(("v3","v5","learnt"), (first,second,third))})


@unittest.skipUnless(READY, "Use the image environment")
class Score(unittest.TestCase):
    def test_multiplicity_and_omissions(self):
        a,b,c,d = event("a",0), event("b",1), event("c"), event("d",0)
        inputs = ([page([a,b], [b,a,a], [c,d])], [dict(id=k) for k in "ab"],
                  [dict(v3=["a","b"], v5=["b","a","a"])], [dict(id=k) for k in "cd"], {512:2})
        self.assertEqual(s.links(*inputs), {"a":(512,0), "b":(512,1), "c":None, "d":(512,0)})
        for update in ({"bucket":True}, {"slot":7}, {"slot":1}, {"unsupported":True}):
            values = deepcopy(inputs)
            values[0][0]["routes"]["v5"]["crops"][-1] = dict(a, **update)
            with self.assertRaises(ValueError):
                s.links(*values)
        changed = deepcopy(inputs)
        changed[2][0]["v5"].reverse()
        with self.assertRaises(ValueError):
            s.links(*changed)
        with self.assertRaises(ValueError):
            s.links(*inputs[:-1], {512:3})

    def test_predict(self):
        table = {"a":(512,0),"b":(512,0),"c":None}
        chars = "".join(chr(1000+i) for i in range(161))
        rows = [dict(bucket=512,slot=0,raw=dict(beam_lm=[3,162], beam=[3,4]))]
        out = s.decode(rows,table,chars,"prior")
        self.assertEqual(out["a"], dict(hyp=chars[2]+chars[130], truncated=False, markers=1))
        self.assertEqual(out["b"],out["a"])
        self.assertEqual(out["c"]["hyp"],"")
        self.assertEqual(s.decode(rows,table,chars,"beam")["b"]["hyp"],chars[2:4])
        for invalid in ([],rows+rows,[dict(rows[0],slot=1)],[dict(rows[0],raw={"beam_lm":[0]})]):
            with self.assertRaises(ValueError):
                s.decode(invalid,table,chars,"prior")

    def test_combine(self):
        old = s.historical()
        readings = dict(a=dict(hyp="৯",truncated=True,markers=1), b=dict(hyp="  ",truncated=False),
                        c=dict(hyp="",truncated=False))
        a,b,c = event("a",0),event("b",1),event("c")
        text,count = s.combine(old.pages, [a,b,c,a], readings)
        self.assertEqual(text, "৯ ৯")
        self.assertEqual(count["empty_crops"], 2)
        self.assertEqual(count["truncated"], 2)
        self.assertEqual(count["markers"], 2)
        self.assertEqual(count["pages_with_truncation"], 1)
        self.assertEqual(count["unsupported"], 1)
        self.assertEqual(count["pages_with_empty_crop"], 1)
        self.assertEqual(s.combine(old.pages, [], readings)[1]["pages_without_detections"], 1)

    def test_primary(self):
        old = s.historical()
        entries = [(None,"1","৩ ৯"),(None,"2","৯")]
        a,b,c = event("a",0),event("b",1),event("c",2)
        records = [page([a,b],[a,c],[a,b]),page([],[],[b])]
        readings = dict(a=dict(hyp="৩",truncated=False), b=dict(hyp="৯",truncated=False),
                        c=dict(hyp="9",truncated=True))
        readers = {k:readings for k in ("prior","v1","beam")}
        result = s.evaluate(old, entries, records, readers, map,
                            dict(pages=2,cp_ref=4,g_ref=4,w_ref=3))
        self.assertEqual(result["totals"]["prior/learnt"]["exact_pages"], 2)
        self.assertEqual(result["totals"]["prior/v5"]["empty_pages"], 1)
        self.assertEqual(result["totals"]["prior/v5"]["pages_with_truncation"], 1)
        change = result["primary"]
        self.assertEqual(change["better"], 2)
        self.assertEqual(change["g_err_delta"], -2)
        self.assertEqual(change["g_delta_pp"], -50)
        self.assertEqual(change["paired_ger_delta_95"], [-100,-33.333])
        self.assertEqual(change["cap_page_delta"], -1)
        self.assertEqual(len(result["changes"]),15)
        with self.assertRaises(ValueError):
            s.evaluate(old, entries, records, readers, map, dict(pages=3))

    def test_host_digest(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root/"v1"
            folder.mkdir(mode=0o700)
            expected = {}
            for name in s.V1:
                p = folder/name
                p.write_bytes(name.encode())
                p.chmod(0o600)
                expected[name] = s.digest(p.read_bytes())
            pins = root/"stock.hashes"
            pins.write_bytes("".join(f"{sha}  {k}\n" for k,sha in expected.items()).encode())
            pins.chmod(0o600)
            pin = s.digest(pins.read_bytes())
            self.assertEqual(s.new_files(root,pin),expected)
            (folder/"summary.json").write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                s.new_files(root,pin)


if __name__ == "__main__":
    unittest.main()
