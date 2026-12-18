import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import hand_numbers as hn


def group(target, name="a", replacement=None):
    for view in hn.VIEWS:
        text = target if view != "blank" else ""
        yield (dict(id=name+view, view=view, label=text, group=name),
               (replacement or {}).get(view, text), .99)


class TestFieldScore(unittest.TestCase):
    def test_complete_includes_negative(self):
        result, flags = hn.fields(group("০০৪", replacement={"blank": "১"}))
        self.assertFalse(flags["a"]["complete"])
        self.assertTrue(flags["a"]["three"])
        self.assertEqual(result["all.positive"]["digits"], 9)
        self.assertEqual(result["adjacent.blank"]["high_wrong"], 1)
        self.assertEqual(result["leading"]["n"], 1)
        self.assertEqual(result["repeated"]["complete"], 0)

    def test_omission(self):
        counts, flags = hn.fields(group("০১", replacement={"small": "", "normal": "১"}))
        self.assertFalse(flags["a"]["complete"])
        self.assertEqual(counts["length_2.positive"]["empty"], 1)
        self.assertEqual(counts["leading.positive"]["leading_drop"], 1)
        self.assertEqual(counts["all.positive"]["edits"], 3)
        self.assertNotIn("adjacent", counts)

    def test_inputs(self):
        rows = list(group("১২৩"))
        with self.assertRaises(ValueError):
            hn.fields(rows[:-1])
        with self.assertRaises(ValueError):
            hn.fields(rows + rows[:1])
        rows[1][0]["label"] = "১২৪"
        with self.assertRaises(ValueError):
            hn.fields(rows)

    def test_checked_join(self):
        refs = [dict(id="a"), dict(id="b")]
        paths = [dict(id="a", ctc=1., hyp=""), dict(id="b", ctc=.9, hyp="৮")]
        self.assertEqual(len(list(hn.join(refs, paths))), 2)
        for bad in (paths[:1], paths[::-1], paths*2):
            with self.assertRaises(ValueError):
                list(hn.join(refs, bad))
        for extra in (dict(ctc=float("nan")), dict(ctc=True), dict(hyp="1"), dict(ctc=2.),
                      dict(hyp="১"*73), dict(ref="")):
            with self.assertRaises(ValueError):
                list(hn.join(refs[:1], [dict(paths[0], **extra)]))

    def test_separate_control(self):
        values = hn.negatives([(dict(label="1", view="large", kind="ascii"), "১", 1.),
                               (dict(label="১2", view="small", kind="mixed"), "১২", .99),
                               (dict(label="", view="small", kind="blank"), "", .95)])
        self.assertEqual(values["negative"]["n"], 2)
        self.assertEqual(values["negative"]["nonempty"], 1)
        self.assertEqual(values["ascii"]["high_nonempty"], 1)
        self.assertEqual(values["mixed"]["value_preserved"], 1)

    def test_paired_groups(self):
        _, a = hn.fields(group("০", replacement={"normal":"১"}))
        _, b = hn.fields(group("০"))
        flags = {k: copy.deepcopy(a if k.startswith("plain") else b) for k in hn.ORDER}
        complete = hn.compare(flags, True)["complete"]
        self.assertEqual(complete["delta_points"], 100.)
        self.assertEqual(complete["interval"], [100., 100.])
        flags["plain-1218"] = b
        self.assertAlmostEqual(hn.compare(flags)["complete"]["delta_points"], 200/3)
        flags["plain-1219"] = {}
        with self.assertRaises(ValueError):
            hn.compare(flags)

    def test_source_and_host_digests(self):
        code = Path(__file__).resolve().parents[1] / "finetune/hand_numbers"
        for name, pin in (("fit_hand", hn.TRAINER), ("hand_ctc", hn.SRC), ("read_hand", hn.LOADER)):
            self.assertEqual(hn.digest(code / (name + ".py")), pin)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "trial").mkdir()
            sample = root / "trial/one"
            sample.write_bytes(b"1")
            (root / "trial.hashes").write_text(hn.digest(sample)+"  one\n")
            self.assertEqual(hn.files(root, "trial", ["one"]), {"one": hn.digest(sample)})
            sample.write_bytes(b"2")
            with self.assertRaises(ValueError):
                hn.files(root, "trial", ["one"])


if __name__ == "__main__":
    unittest.main()
