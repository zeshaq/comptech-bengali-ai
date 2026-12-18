"""Small invented transfers. No model, prior study records or documents."""
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

READY = all(find_spec(k) for k in ("numpy","PIL","cv2"))
if READY:
    from eval import bong_score88 as s


def item(slot, box=0):
    return dict(bucket=512 if slot is not None else None, slot=slot, box=[box,0,16,4],
                unsupported=slot is None, raster_sha256="a"*64 if slot is not None else None)


def entry(a):
    return dict(a, id=s.key(a))


def candidate(hyp, value=1):
    return dict(hyp=hyp, truncated=False, markers=0, path=[value])


@unittest.skipUnless(READY, "Use the image environment")
class Score(unittest.TestCase):
    def test_geometry_and_repetition(self):
        group = [item(0),item(0),item(None)]
        now = [dict(index=0,routes={m:dict(crops=deepcopy(group)) for m in s.METHODS})]
        before = [dict(index=0,routes={"learnt":dict(crops=[item(4),item(4),item(None)])})]
        args = (now,before,[[x["box"] for x in group]],{512:1})
        with patch.object(s,"ROWS",3):
            out = s.aligned(*args)
            self.assertEqual([x["id"] for x in out["base"][0]],[(512,0),(512,0),None])
            self.assertEqual([x["id"] for x in out["archive"][0]],[(512,4),(512,4),None])
            for changes in (dict(box=[0,0,10,4]), dict(slot=1), dict(raster_sha256="b"*64)):
                other = deepcopy(args)
                other[0][0]["routes"]["base"]["crops"][0].update(changes)
                with self.assertRaises(ValueError):
                    s.aligned(*other)
            now[0]["routes"]["learned"]["crops"].pop()
            with self.assertRaises(ValueError):
                s.aligned(*args)

    def test_digits_and_losses(self):
        self.assertEqual(s.digits("A০.01-২"),("০01২",(0,0,1,2)))
        self.assertNotEqual(s.digits("০১")[1],s.digits("১")[1])
        a,b,z = entry(item(0)), entry(item(1,1)), entry(item(None))
        reader = {a["id"]:candidate("০১"), b["id"]:candidate("01",2), None:candidate("")}
        before = [([a,a],reader,"০১ ০১"),([z],reader,"")]
        after = [([b,z],reader,"01"),([b],reader,"01")]
        data = s.drift(before,after)
        self.assertEqual(data["crops"],dict(n=3, text=3, digits=3, script_only=1, value=2, new_empty=1, recovered=1))
        self.assertEqual(data["pages"],dict(n=2, text=2, digits=2, script_only=0, value=2, new_empty=0, recovered=1))
        self.assertEqual(data["raw_path"],2)
        self.assertEqual(data["boxes"],2)
        self.assertEqual(data["buckets"],2)
        for name in ("new_unsupported","recovered_support","new_unsupported_pages","recovered_support_pages"):
            self.assertEqual(data[name],1)

    def test_raw_and_marker_disagreement(self):
        chars = "কখ"+"গ"*159
        row = dict(bucket=512,slot=0,raw=dict(beam=[162],beam_lm=[131]))
        prior = s.readings([row],chars,"prior")
        beam = s.readings([row],chars,"beam")
        current = entry(item(0))
        self.assertIsNone(prior[None]["path"])
        result = s.drift([([current],prior,"গ")],[([current],beam,"গ")])
        self.assertEqual(result["markers"],1)
        self.assertEqual(result["raw_path"],1)
        self.assertEqual(result["crops"]["text"],0)

    def test_consistency_requires_every_check(self):
        inputs = (dict(paired_ger_delta_95=[-1,-.1],better=3,worse=2),
                  dict(groups=dict(fewer=2,more=1)), dict(pages=dict(new_empty=0),new_unsupported_pages=0))
        self.assertTrue(s.consistent(*inputs))
        for i,diff in ((0,dict(better=2)),(0,dict(paired_ger_delta_95=[-1,0])),
                       (1,dict(groups=dict(fewer=1,more=1))),(2,dict(pages=dict(new_empty=1))),
                       (2,dict(new_unsupported_pages=1))):
            values = deepcopy(inputs)
            values[i].update(diff)
            self.assertFalse(s.consistent(*values))

    def test_scores_and_archive(self):
        seven = s.old.historical()
        entries = [(None,"a","০"),(None,"b","০")]
        a,b = entry(item(0)),entry(item(1,1))
        reader = {a["id"]:candidate("0"),b["id"]:candidate("০",2)}
        routes = {"base":[[a],[a]], "learned":[[b],[b]], "median":[[a],[b]], "archive":[[a],[a]]}
        readers = {mode+"/"+route: reader for mode in s.old.MODES for route in routes}
        archive = dict(pages=2,crops=2,g_err=2,g_ref=2,w_err=2,w_ref=2,cp_err=2,cp_ref=2,
                       cer=100.,ger=100.,wer=100.,empty_pages=0,empty_crops=0,markers=0,unsupported=0,
                       pages_without_detections=0,pages_with_empty_crop=0,pages_with_unsupported=0,
                       exact_pages=0,pages_with_truncation=0,truncated=0)
        totals = {mode+"/learnt":archive for mode in s.old.MODES}
        with patch.object(s,"ROWS",2), patch.object(seven,"REFERENCE",dict(pages=2,cp_ref=2,g_ref=2,w_ref=2)):
            result = s.evaluate(seven,entries,routes,readers,map,totals)
            self.assertEqual([len(result[k]) for k in ("totals","changes","influence","drift")],[8,6,6,8])
            self.assertEqual(result["totals"]["beam/learned"]["exact_pages"],2)
            self.assertEqual(result["changes"][s.PRIMARY]["g_err_delta"],-2)
            self.assertEqual(result["drift"][s.PRIMARY]["pages"]["script_only"],2)
            self.assertEqual(result["influence"][s.PRIMARY]["omit_one_group_pp"],[-100.,-100.])
            self.assertTrue(result["consistent"])
            archive["empty_crops"] = 1
            with self.assertRaises(ValueError):
                s.evaluate(seven,entries,routes,readers,map,totals)

    def test_no_references_before_seal(self):
        with TemporaryDirectory() as parent, patch.object(s,"plan") as plan:
            lab = Path(parent)
            folder = lab/"bong88"
            folder.mkdir(mode=0o700)
            plan.return_value = (dict(crops="a"*64,inputs="b"*64), None)
            prepared = s.prepare(lab,"a"*64)
            with patch.object(s.obs,"_sealed") as observed:
                with self.assertRaises(ValueError):
                    s.score(lab,"c"*64,"d"*64,"e"*64,1)
                (folder/"decoded.lock").touch(mode=0o600)
                with self.assertRaises(ValueError):
                    s.score(lab,prepared,"d"*64,"e"*64,1)
                observed.assert_not_called()
                with self.assertRaises(ValueError):
                    s.prepare(lab,"a"*64)


if __name__ == "__main__":
    unittest.main()
