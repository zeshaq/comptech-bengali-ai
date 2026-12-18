"""Test referral logic without any references, images or model artifacts."""
from decimal import Decimal
import unittest

from eval import print_review81_decisions as study


def sample(text="১২",score=Decimal(".99")):
    return {k:[dict(box=[1,2,15,22],text=text,score=score)] for k in study.KEYS}


class Decision(unittest.TestCase):
    def test_acceptance_at_exact_limit_and_blank(self):
        self.assertTrue(all(study.decide(sample()).values()))
        self.assertTrue(all(study.decide({k:[] for k in study.KEYS}).values()))
        self.assertEqual(sum(study.decide(sample("")).values()),1)
        self.assertEqual(sum(study.decide(sample(score=Decimal(".9899999999999999"))).values()),1)

    def test_disagreement(self):
        cases=[(("relative",1218),["joint"]), (("varied",1219),["readers","joint"]),
               (("focus",1217),["boundaries","joint"]),
               (("varied",1217),["readers","boundaries","joint"])]
        for key,failed in cases:
            for edit in (dict(text="12"),dict(box=[1,2,16,22])):
                words=sample()
                words[key][0].update(edit)
                self.assertEqual({k for k,v in study.decide(words).items() if not v},set(failed))
            words=sample()
            words[key][0]["score"]=Decimal(".4")
            if key==("varied",1217):
                failed=[*failed,"single"]
            self.assertEqual({k for k,v in study.decide(words).items() if not v},set(failed))

    def test_normalize_comparison_only(self):
        data=sample("কো")
        data["both",1219][0]["text"]="কো"
        self.assertTrue(all(study.decide(data).values()))
        self.assertEqual(data["both",1219][0]["text"],"কো")
        self.assertNotEqual(data["both",1219][0]["text"],"কো")

    def test_reject_unsigned_or_rounded_scores(self):
        for val in (True,.99,-1,Decimal("0.9899999999999999999999999")):
            with self.assertRaises(ValueError):
                study.decide(sample(score=val))
        data=sample()
        data.pop(("varied",1219))
        with self.assertRaises(ValueError):
            study.decide(data)

    def test_driver(self):
        self.assertEqual(study.study.source_pin(),study.PROGRAM)
        self.assertEqual(study.digest(study.Path(study.lock.__file__).with_name("REVIEW81.md")),study.PLAN)
