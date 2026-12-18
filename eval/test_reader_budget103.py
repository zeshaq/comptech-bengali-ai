"""Invented pages and local pinned parsers only. Use the drill Python -IB to exercise both ends."""
from base64 import b64decode
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import reader_budget103 as b
else:
    if sys.flags.isolated:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import reader_budget103 as b


class Accounting(unittest.TestCase):
    def test_percentile_rounding_and_order(self):
        d = b.stats(range(1,97))
        self.assertEqual(d, dict(n=96,minimum=1,maximum=96,p95=92,median=48.5,total=4656))
        self.assertEqual(b.stats(range(100))["p95"],94)
        self.assertNotEqual(b.costs([[1,2],[2]])["ordered"],b.costs([[2,1],[2]])["ordered"])
        for bad in ([],[1,True],[1.5],[-1]):
            with self.assertRaises(ValueError):
                b.stats(bad)

    def test_matching_cost_mismatched_evidence(self):
        a = dict(ordinal=0, turn=90, style="sans-bold", png=[32], reserved=[2200],
                 stage="accepted",admitted={"sample":False},equal_record=False,observed="a"*64)
        first = [dict(a,ordinal=i) for i in range(96)]
        other = deepcopy(first)
        other[22]["observed"] = "b"*64
        self.assertEqual(b.compare(first, other), dict(budget=0,stage=0,cost=0,evidence=1))
        other.reverse()
        with self.assertRaises(ValueError):
            b.compare(first,other)


class _Pinned:
    @classmethod
    def setUpClass(cls):
        b.identity()
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        paths = (Path.home()/"comptech-document-reader", Path.home()/"comptech-ai-gateway")
        cls.backend = stack.enter_context(b.transport.isolated(*paths))
        cls.adapter = stack.enter_context(b.extraction.isolated(*paths))
        from bench.bridge import contract
        cls.api = contract
        source = next(b.prior.panel())
        # Four copies of a two-band example to exercise ordinal 7.
        cls.pixels = b64decode(source["pixels"],validate=True)*4
        cls.nonce = "b"*32
        cls.w, cls.h = source["width"],source["height"]*4
        png = contract.png.encode(cls.w,cls.h,cls.pixels)
        cls.origin = b.digest(b64decode(png))
        cls.bands, cls.look = [], {}
        for i,(top,bottom) in enumerate(contract.layout.line_bands(cls.w,cls.h,cls.pixels)):
            url = contract.layout.line_png(cls.w,cls.pixels,top,bottom)
            key = b.digest(b64decode(url))
            cls.bands.append(dict(id=key,bounds=[0,top,cls.w,bottom],crop_version=f"contrast-v1-line-v1-{cls.nonce}-{i}"))
            item = dict(id=key,image_sha256=key,img=key+".png",width=cls.w,height=bottom-top)
            words = []
            for word in source["rows"][i%2]["words"]:
                x,y,u,v = word["bounds"]
                dy = (i//2)*source["height"]-top
                words.append(dict(text=word["text"],score=.94,box=[x,y+dy,u,v+dy]))
            (x,y,_,v),(_,t,r,m) = [w["box"] for w in words]
            obs = dict(item,words=words,extent=[x,min(y,t),r,max(v,m)],contrast=255,gaps=[])
            cal = dict(id=key,word_scores=[.87,.891],line_score=.68)
            cls.look[key] = item,obs,cal
        assert len(cls.bands) == 8
        cls.sample = dict(copy=dict(copy_version="contrast-v1",width=cls.w,height=cls.h,clockwise=0),
                          nonce=cls.nonce,bands=cls.bands)

    def run_page(self,issuer=0):
        account = self.api.ACCOUNTS[issuer]
        page = b.build_page(self.api,account,self.sample,self.pixels)
        context = SimpleNamespace(version=page.version,image=self.origin,call=page.call_id,
                                  correlation=page.correlation_id)
        ids = set()
        calls = [b.prepared_call(self.api,account,context,band,part,ids)[0]
                 for band,part in zip(self.bands,page.parts,strict=True)]
        return page,calls,list(b.replies(page,self.bands,self.look))

    def test_boundaries(self):
        parts = tuple(self.api.Part("",b"a") for _ in range(8))
        self.assertEqual(len(parts)*(2048+1),sum(p.reserved for p in parts))
        self.assertEqual(b.preflight(self.api,parts),dict(sample=False,development=True))
        for n in (79999,80000,80001,240000,240001):
            one = [self.api.Part("",b"a"*(2*(n-b.CAP)))]
            self.assertEqual(b.preflight(self.api,one),dict.fromkeys(b.POLICIES,n<=80000))
        eleven = tuple(self.api.Part("",b"a") for _ in range(11))
        self.assertFalse(any(b.preflight(self.api,eleven).values()))

    def test_issued_versions_and_preservation(self):
        with self.assertRaises(PermissionError):
            sys.audit("socket.test")
        views = []
        versions = set()
        for issuer in (0,1):
            page,calls,readings = self.run_page(issuer)
            stage,lines,attempts = b.exchange(self.backend,page,calls,readings)
            self.assertEqual(stage,"accepted")
            self.assertEqual(len(lines),8)
            self.assertEqual(sum(r["reader_usage"]["total_tokens"] for r in attempts),1120)
            self.assertEqual(lines[0]["confidence"],.68)
            self.assertEqual(lines[1]["words"][1]["confidence"],.891)
            self.assertEqual(b.preflight(self.api,page.parts),dict(sample=False,development=True))
            views.append(b.encode(lines))
            versions.update(p.version for p in page.parts)
        self.assertEqual(len(versions),16)
        self.assertEqual(*views)

    def test_bad_last_version_retains_usage_and_no_text(self):
        page,calls,readings = self.run_page(0)
        last,n = readings[-1]
        readings[-1] = replace(last,fault="wrong_version"),n
        stage,lines,attempts = b.exchange(self.backend,page,calls,readings)
        self.assertEqual((stage,lines),("content_rejected",[]))
        self.assertEqual(len(attempts),8)
        self.assertEqual(attempts[7]["accepted_rebuilt"],0)
        self.assertTrue(all(a["accepted_rebuilt"] > 0 for a in attempts[:7]))
        self.assertIn("reader_usage",attempts[7])

    def test_failed_usage_and_prompt_rebinding(self):
        page,calls,readings = self.run_page(1)
        bad,n = readings[1]
        readings[1] = replace(bad,usage=dict(bad.usage,total_tokens=1)),n
        stage, lines, attempts = b.exchange(self.backend,page,calls,readings)
        self.assertEqual((stage,lines,len(attempts)),("native_rejected",[],2))
        self.assertNotIn("native_usage",attempts[-1])
        for field in ("crop_version","id"):
            sample = deepcopy(self.sample)
            sample["bands"][0][field] = "0"*64
            with self.assertRaises(ValueError):
                b.build_page(self.api,self.api.ACCOUNTS[0],sample,self.pixels)

    def test_cumulative_overflow(self):
        page,calls,readings = self.run_page()
        # Keep native and rebuilt single replies legal in the original parser.
        first = b.transport._attempt
        def force(crop,page,part,call,seen,remaining,record):
            if part.index == 0:
                stage,lines,size = first(crop,page,part,call,seen,remaining,record)
                return stage,lines,remaining-1
            return first(crop,page,part,call,seen,remaining,record)
        with patch.object(b.transport,"_attempt",force):
            stage,lines,attempts = b.exchange(self.backend,page,calls,readings)
        self.assertEqual((stage,lines,len(attempts)),("page_too_large",[],2))
        self.assertIn("native_usage",attempts[-1])
        self.assertNotIn("reader_usage",attempts[-1])


if __name__ == "__main__":
    if sys.flags.isolated and sys.dont_write_bytecode:
        class Pinned(_Pinned, unittest.TestCase):
            pass
    unittest.main()
