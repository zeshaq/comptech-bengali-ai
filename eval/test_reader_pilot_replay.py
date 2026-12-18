"""Unit cases for loss-checked pilot projections. Use reader_pilot_replay.py for the full drill."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

if __package__:
    from . import reader_pilot_replay as r
else:
    if sys.flags.isolated:
        sys.path.insert(0,str(Path(__file__).resolve().parent))
    import reader_pilot_replay as r


a = r.adapter


def row():
    return dict(text="A ০৭",box=[7,7,110,32],
                words=[dict(text="A",box=[7,7,15,32]),dict(text="০৭",box=[40,7,110,32])])


def fixture_data():
    ref = dict(id="fake",document="doc",sha256="c"*64,width=150,height=60,lines=[row()],fields=[[0,1,2]])
    obs = dict(id="fake",sha256=ref["sha256"],status="ok",lines=[row()],page_flag=False,flags=[])
    return ref,obs


class Projection(unittest.TestCase):
    def test_half_open(self):
        self.assertEqual(a.original([3,4,11,17],9,55,73,0),[3,13,11,26])
        self.assertEqual(a.original([3,4,11,17],9,55,73,90),[13,44,26,52])
        self.assertEqual(a.original([3,4,11,17],9,55,73,180),[44,47,52,60])
        self.assertEqual(a.original([3,4,11,17],9,55,73,270),[47,3,60,11])
        for turn in (1,90.,True,-90,360):
            with self.assertRaises(ValueError):
                a.original([3,4,11,17],9,55,73,turn)
        for box in ([0,0,55,65],[0,0,56,64],[0,-1,2,6],[0,0,0,3],[False,1,3,4]):
            with self.assertRaises(ValueError):
                a.original(box,9,55,73,90)

    def test_separator(self):
        source = row()
        for sep in (" ","","\u00a0","  ","\u2009"):
            text = "A"+sep+"০৭"
            converted = a.line_record(dict(source,text=text))
            self.assertEqual("".join(w["before"]+w["text"] for w in converted["words"]),text)
        for text in ("A ০৭ ৯","A 07","A ০৭ "," A ০৭","A\n০৭","A","০৭ A"):
            with self.assertRaises(a.Unsupported):
                a.line_record(dict(source,text=text))
        source["words"][1]["text"] = "০ ৭"
        with self.assertRaises(a.Unsupported):
            a.line_record(source)

    def test_failure_without_warning(self):
        ref,obs = fixture_data()
        for status in ("rejected","overflow"):
            for visible in (True,False):
                blocked = dict(obs,lines=[],page_flag=visible,status=status)
                gold,pred = a.project(ref,blocked)
                report = a.pilot_score.page(gold,pred)
                self.assertEqual(report["numeric"]["raw_error_fields"],1)
                self.assertEqual(report["numeric"]["silent_fields"],int(not visible))
                self.assertEqual(report["counts"]["page_failure"],int(visible))
                self.assertEqual(report["counts"]["automatic_correct"],0)
            with self.assertRaises(ValueError):
                a.project(ref,dict(obs,status=status))

    def test_warning_coverage(self):
        ref,obs = fixture_data()
        obs["lines"][0].update(text="A 07")
        obs["lines"][0]["words"][1]["text"] = "07"
        warning = [[40,7,110,32]]
        result = a.pilot_score.page(*a.project(ref,dict(obs,flags=warning)))
        self.assertEqual(result["counts"]["automatic_predictions"],1)
        self.assertEqual(result["numeric"]["silent_fields"],0)
        self.assertEqual(result["numeric"]["raw_error_fields"],1)
        for bad in ([[41,7,110,32]],[[110,7,120,32]],[[5,5,109,32]]):
            with self.assertRaises(a.Unsupported):
                a.project(ref,dict(obs,flags=bad))
        obs["lines"][0]["words"][1]["box"] = [41,7,110,32]
        with self.assertRaises(a.Unsupported):
            a.project(ref,dict(obs,flags=warning))

    def test_source_check(self):
        ref,obs = fixture_data()
        for edited in (dict(obs,id="wrong"),dict(obs,sha256="a"*64),dict(obs,page_flag=1)):
            with self.assertRaises(ValueError):
                a.project(ref,edited)
        with self.assertRaises(ValueError):
            a.page(b"{}")
        raw = b'{"width":10,"height":20,"pixels":"AA==","lines":[]}'
        with patch.object(a,"SHEET",sha256(raw).hexdigest()), self.assertRaises(ValueError):
            a.page(raw)

    def test_retained_usage(self):
        rows = [dict(line_index=i,native_usage=r.usage(i),reader_usage=r.usage(i),stage="accepted")
                for i in range(4)]
        baseline = dict(attempts=rows,status="ok",stage="accepted")
        self.assertEqual(r.receipts(baseline,"intact")["reader_usage_total_tokens"],496)
        for change in (dict(line_index=True),dict(reader_usage=None),dict(extra=0),dict(native_usage=r.usage(2))):
            wrong = deepcopy(baseline)
            wrong["attempts"][1].update(change)
            with self.assertRaises(ValueError):
                r.receipts(wrong,"intact")
        with self.assertRaises(ValueError):
            r.receipts(dict(baseline,attempts=rows[:3]),"intact")

    def test_partial_page(self):
        with self.assertRaises(ValueError):
            a.observation(dict(status="rejected",lines=[row()]),[],{},0)

    def test_duplicate_evidence(self):
        ref,obs = fixture_data()
        line = obs["lines"][0]
        line["words"].append(deepcopy(line["words"][-1]))
        line["text"] += " ০৭"
        result = a.pilot_score.page(*a.project(ref,obs))
        self.assertEqual(result["counts"]["raw_correct"],2)
        self.assertEqual(result["counts"]["extra_words"],1)
        self.assertEqual(result["counts"]["silent_pages"],1)
        self.assertEqual(result["numeric"]["raw_split_fields"],1)
        self.assertEqual(result["numeric"]["raw_extra_numeric_words"],1)
        self.assertEqual(result["numeric"]["raw_error_fields"],1)

    def test_extra_not_in_field(self):
        ref,obs = fixture_data()
        line = obs["lines"][0]
        line["words"][0]["text"] = "9"
        line["text"] = "9 ০৭"
        result = a.pilot_score.page(*a.project(ref,obs))
        self.assertEqual(result["counts"]["raw_correct"],1)
        self.assertEqual(result["numeric"]["raw_exact_fields"],1)
        self.assertEqual(result["numeric"]["silent_fields"],0)
        self.assertEqual(result["numeric"]["silent_extra_numeric_words"],1)
        self.assertEqual(result["numeric"]["silent_pages"],1)

    def test_numeric_scope(self):
        ref,obs = fixture_data()
        for token in ("½","Ⅻ","A−","+"):
            line = obs["lines"][0]
            line["words"][0]["text"] = token
            line["text"] = token+" ০৭"
            counted = a.pilot_score.page(*a.project(ref,obs))["numeric"]
            self.assertEqual(counted["silent_pages"],1)
            self.assertEqual(counted["silent_fields"],int(token in ("A−","+")))
            self.assertEqual(counted["silent_extra_numeric_words"],int(token in ("½","Ⅻ")))

    def test_wrong_numeric_address(self):
        counts = dict(zip(r.KEYS,r.LEDGER["script"],strict=True))
        counts.update(words=9,lines=4,numeric_fields=4,covered_numeric_errors=0,failed_pages=0)
        events = [dict(field=[2,1,2],observed=[[1,1]],conflict_lines=[],covered=False,kinds=["misread","script"])]
        with self.assertRaisesRegex(ValueError,"Wrong numeric event"):
            r.compare("script",None,None,counts,events)

    def test_copy_frame(self):
        doc = dict(width=150,height=60)
        reply = dict(text="A",confidence=.8,script="Latin",bounds=[9,1,13,3])
        crop = r.t.Crop(5,17,dict(reply,words=[dict(reply)]),r.usage(0))
        normal = dict(page=1,copy_version="contrast-v1-cw90",coordinates="pixels-top-left",bounds=[9,6,13,8])
        original = dict(normal,copy_version="original-v1",bounds=[6,137,8,141])
        item = dict(text="A",confidence=.8,script="Latin",box=normal,original_box=original)
        result = dict(status="ok",lines=[dict(item,words=[dict(item)])])
        self.assertEqual(a.observation(result,[crop],doc,90)[0]["box"],original["bounds"])
        for diff in (dict(box=original),dict(original_box=normal),dict(text="B"),dict(confidence=.7),
                     dict(original_box=dict(original,page=True))):
            changed = deepcopy(result)
            changed["lines"][0]["words"][0].update(diff)
            with self.assertRaises(ValueError):
                a.observation(changed,[crop],doc,90)


if __name__ == "__main__":
    unittest.main()
