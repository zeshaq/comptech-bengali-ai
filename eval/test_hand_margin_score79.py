"""Invented reference and crop-slot linkage tests, with no private corpus."""
import json
import unittest
from eval import hand_margin_score79 as driver


def encode(rows):
    return b"\n".join(json.dumps(d).encode() for d in rows)


def example():
    boxes={"candidate":[[[0,0,10,10],[5,2,15,12],[0,20,100,21]]]}
    rows=[]
    for i,box in enumerate(boxes["candidate"][0],1):
        n,b=driver.metrics.width(box)
        rows.append(dict(ordinal=i,box_r=box,actual_box_r=box,natural=n,bucket=b,
                         unsupported=b is None,slot=0 if b is not None else None))
    links=[dict(routes=dict(candidate=dict(crops=rows)))]
    traces=[dict(bucket=512,slot=0,raw=dict(beam_lm=[1,2]))]
    return links,boxes,traces


class TestLedger(unittest.TestCase):
    def test_other_rows_do_not_unlock_labels(self):
        raw=encode([dict(ref="৭")])+b"\nnot-json\nstill-not-json"
        slots=encode([dict(bucket=512,slot=0,split="fit",index=0,strict=False),
                      dict(bucket=512,slot=0,split="blind"),dict(bucket=512,slot=19,split="fit")])
        self.assertEqual(driver.selected(raw,slots,{(512,0)},"৭"),{(512,0):"৭"})
        with self.assertRaises(ValueError):
            driver.selected(raw,slots,{(768,0)},"৭")
        with self.assertRaises(ValueError):
            driver.selected(raw,slots,{(512,0)},"৯")

    def test_orphan_and_repeated_uses(self):
        links,boxes,rows=example()
        out=driver.aligned(links,boxes,rows,"ab",{512:1})
        self.assertEqual([v["text"] for v in out["candidate"][0]],["ab","ab",""])
        with self.assertRaises(ValueError):
            driver.aligned(links,boxes,rows+[dict(rows[0],slot=1)],"ab",{512:2})

    def test_wrong_order_and_missing_slots(self):
        for key,value in (("ordinal",2),("box_r",[1,2,3,4]),("natural",35),("bucket",768),("slot",4)):
            links,boxes,rows=example()
            links[0]["routes"]["candidate"]["crops"][0][key]=value
            with self.assertRaises(ValueError):
                driver.aligned(links,boxes,rows,"ab",{512:1})
