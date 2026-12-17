"""Synthetic geometry and scoring checks. No model data or prior corpora."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import print_tracking_metrics as m


def word(text, a, b):
    return dict(text=text, score=1, box=[a,2,b,12])


def ref(two):
    values = [word("০৫",24,34),word("০৫",38,48)] if two else [word("০৫০৫",24,48)]
    return dict(kind="target", blank=False, words=[word("A",1,10),word("B",12,21),*values,word("C",52,62)])


def ink(words):
    mask = np.zeros((16,64),dtype=bool)
    for w in words:
        x, y, u, v = w["box"]
        mask[y:v,x:u] = True
    return mask


def examine(gold, result, mask):
    return m.reading(gold,result,m.structure(gold,result,mask,[]))


class Measurements(unittest.TestCase):
    def setUp(self):
        self.two, self.one = ref(True), ref(False)
        self.mask = ink(self.two["words"])

    def test_unchanged_and_loss_to_merge(self):
        sep, merged = self.two["words"], self.one["words"]
        good = examine(self.two,sep,self.mask)
        bad = examine(self.two,merged,self.mask)
        changes = m.compare(self.two,good,bad,sep,merged)
        self.assertEqual((good[0]["pair_exact"], bad[0]["joined"], changes["exact_pair_to_join"]), (1,1,1))
        self.assertEqual((changes["lost"], changes["same_box"], changes["retained"]), (2,3,3))
        c, _ = examine(self.one,sep,self.mask)
        self.assertEqual((c["single_split"], c["single_exact"], c["extras"]), (1,0,2))

    def test_ambiguous_target_has_no_credit(self):
        data = dict(kind="target", alternatives=[self.one,self.two])
        for interpretation, category in ((self.one,"fits_one"),(self.two,"fits_two")):
            result = m.ambiguous(data,interpretation["words"],self.mask,[])
            self.assertEqual(result[category],1)
            self.assertNotIn("correct",result)
        self.assertEqual(m.ambiguous(data,[],self.mask,[])["neither"],1)

    def test_box_contact_without_ink(self):
        # A thin stripe enters the second code's upper left corner, which is paper.
        self.mask[2:4,38:40] = False
        bridge = [dict(box=[24,2,40,4])]
        c, _ = m.structure(self.two,bridge,self.mask,[])
        self.assertEqual((c["box_joined"],c["joined"]), (1,0))
        bridge[0]["box"][2] = 38
        self.assertEqual(m.structure(self.two,bridge,self.mask,[])[0]["box_joined"],0)
        bridge[0]["box"][2] = 41
        self.assertEqual(m.structure(self.two,bridge,self.mask,[])[0]["joined"],1)

    def test_original_faint_and_rule(self):
        faint = np.where(self.mask,203,247).astype("uint8")
        original = m.ink.Line.observe(faint)
        self.assertFalse(original.extent)
        self.assertEqual(m.partition(original,[]),[])
        self.assertRaises(ValueError,m.partition,original,[[0,0,8,10]])
        c, _ = examine(self.two,[],self.mask)
        self.assertEqual((c["missed"], c["no_mask"], c["untouched_codes"]), (5,1,2))
        print_ink = np.where(self.mask,66,247).astype("uint8")
        print_ink[14,1:63] = 103
        rule = m.ink.Line.observe(print_ink)
        self.assertEqual(rule.gaps,[])
        self.assertEqual(m.partition(rule,[[1,2,63,15]]),[])
        emitted = [dict(box=[1,2,63,15],text="",score=0)]
        c, _ = examine(self.two,emitted,self.mask)
        self.assertEqual((c["joined"],c["code_flank_crossing"],c["empty_text"]),(1,1,1))

    def test_script_value_blank_and_empty(self):
        pair = [dict(w) for w in self.two["words"]]
        pair[2]["text"], pair[3]["text"] = "05", "৫"
        c, _ = examine(self.two,pair,self.mask)
        self.assertEqual((c["code_value"],c["script_only"],c["dropped_zero"],c["pair_exact"]), (1,1,1,0))
        self.assertEqual((c["high"],c["high_wrong"]), (5,2))
        blank = dict(kind="negative", words=[], blank=True)
        a, _ = examine(blank,[word("",1,10)],self.mask)
        self.assertEqual((a["extras"],a["blank_correct"],a["blank_regions"],a["blank_text"]), (1,0,1,0))

    def test_raw_vs_nfc(self):
        before = [word("\u0995\u09cb",1,10)]
        after = [word("\u0995\u09c7\u09be",1,10)]
        gold = dict(kind="bn",words=before,blank=False)
        c,_ = examine(gold,after,self.mask)
        self.assertEqual((c["correct"],c["literal"],c["positive_exact"]),(1,0,1))


class Verification(unittest.TestCase):
    def setUp(self):
        self.item = dict(img="sample.png",id="example",image_sha256="example",width=64,height=16)
        self.raw = json.dumps(dict(self.item,words=[word("Z",1,10)])).encode()

    def test_strict_parse(self):
        self.assertEqual(m.decode(self.raw,self.item),[word("Z",1,10)])
        for bad in (self.raw.replace(b"64",b"64.0"), self.raw.replace(b'"Z"',b'"X Y"'),
                    self.raw.replace(b'"Z"',b'"AAAAAAAAAAAA"'), self.raw.replace(b'"score": 1',b'"score": 1.0000000000000001'),
                    self.raw.replace(b'"score": 1',b'"score": true'), self.raw.replace(b'"Z"',b'"Z", "text":"Z"')):
            self.assertRaises(ValueError,m.decode,bad,self.item)
        self.assertRaises(ValueError,m.decode,self.raw,dict(self.item,id="switched"))

    def test_pins_and_order(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"predictions.jsonl"
            path.write_bytes(self.raw+b"\n")
            paths = {k:{s:path for s in m.SEEDS} for k in m.METHODS}
            _, proof = m.files(paths,1)
            self.assertEqual(proof["expanded"][1217],sha256(path.read_bytes()).hexdigest())
            m.files(paths,1,proof)
            proof["expanded"][1217] = "0"*64
            self.assertRaises(ValueError,m.files,paths,1,proof)
            self.assertRaises(ValueError,m.files,paths,2)
            del paths["relative"][1217]
            paths["relative"][1217.] = path
            self.assertRaises(ValueError,m.files,paths,1)
            del paths["original"][1217]
            self.assertRaises(ValueError,m.files,paths,1)
            self.assertRaises(ValueError,m.score,Path(tmp),"x",paths,paths)

    def test_observation_rejects_changed_cut_across_readers(self):
        target = ref(True)
        pixels = np.where(ink(target["words"]),45,245).astype("uint8")
        paper = np.full_like(pixels,245)
        base = json.dumps(dict(self.item, words=target["words"])).encode()
        streams = {k:{s:[base] for s in m.SEEDS} for k in m.METHODS}
        with patch.object(m.ink,"load_image",return_value=pixels), patch.object(m.panel,"canvas",return_value=(paper,"plain")):
            args = (Path("."),dict(target,**self.item,group="g"),{"g":{}},streams,0)
            data = m.observations(*args)
            self.assertEqual(data["compact"][1218][0][0]["pair_exact"],1)
            streams["compact"][1219][0] = json.dumps(dict(self.item,words=ref(False)["words"])).encode()
            self.assertRaises(ValueError,m.observations,*args)

    def test_joint_resampling(self):
        groups = {}
        for k in range(256):
            arms = {}
            for method in m.METHODS:
                cells = {}
                for scope, num, den in m.RATES.values():
                    c = cells.setdefault(scope,Counter())
                    c[den] = 30
                    c[num] = 15 if method != "expanded" else (21 if k%2 else 9)
                arms[method] = cells
            groups[k] = arms
        results = m.intervals(groups)
        x = results["compact"]["placed"]
        self.assertEqual((x["delta_pp"],x["group_up"],x["group_down"]),(0,128,128))
        self.assertEqual(x,results["parent"]["pages"])
        self.assertLess(x["interval_pp"][0],0)
        self.assertGreater(x["interval_pp"][1],0)


if __name__ == "__main__":
    unittest.main()
