"""Use invented inputs to exercise cutoff boundaries, paired captures and protected losses."""
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if __package__:
    from . import print_letter100_study as s, test_print_verify96 as fixture
else:
    import print_letter100_study as s
    import test_print_verify96 as fixture

m, data = s.metrics, s.data
word, raw, example = fixture.word, fixture.raw, fixture.example


def letter(j=0, capture="original", index=0):
    ref = example("digits", capture, index=index)
    t = fixture.digits
    ref["words"][0]["text"] = t[:j]+"F"+t[j+1:]
    return dict(ref, view="letter", id=sha256(("letter"+ref["id"]).encode()).hexdigest())


class Letter(unittest.TestCase):
    def test_cutoffs(self):
        v = np.array([2, 42, 4, 4, -135, -100], dtype=np.float32)
        w = v.astype(np.float64)
        w[2] = np.nextafter(w[2], np.inf)
        scores = dict(local=v, pooled=w)
        views = ["digits", "letter", "amount", "digits", "letter", "amount"]
        c = m.calibrate(views, scores, 2)
        self.assertEqual(c["thresholds"], dict(local=4., pooled=float(w[2])))
        self.assertEqual(c["evidence"]["local"], dict(ties=2, vetoed_letters=1, genuine=4, letters=2))
        self.assertEqual(c["evidence"]["pooled"]["ties"], 1)
        with self.assertRaises(ValueError):
            m.calibrate(views[::-1][:-1], scores, 2)
        v[4] = np.inf
        with self.assertRaises(ValueError):
            m.calibrate(views, scores, 2)

    def test_scopes(self):
        for i, name in ((0, "first"), (6, "interior"), (7, "last")):
            keys = set(m.scopes(letter(i)))
            self.assertTrue({"letter/position/"+name, "letter/case/upper", "letter/leading/true",
                             "letter/script/bengali", "letter/length/8"} <= keys)
        with self.assertRaises(ValueError):
            list(m.scopes(dict(letter(), length=10)))

    def test_cluster(self):
        a = dict(original=(1,0), jpeg65=(1,0))
        b = dict(original=(0,0), jpeg65=(1,1))
        p = m.paired(dict(z=a, b=b), 2)
        self.assertEqual((p["groups_changed"], p["delta"], p["both_removed"]), (1,2,1))
        self.assertEqual(p["delta_pp"], 50)
        self.assertEqual(p["interval_pp"], [0., 100.])
        for bad in ({"original":(1,0)}, dict(b, jpeg65=(0,1)), dict(b, other=(1,1))):
            with self.assertRaises(ValueError):
                m.paired({"a":bad}, 1)

    def test_loss_when_not_comparable(self):
        c = m.base.proposal(example(), [], raw("a"))
        removed = m.guarded(c, True)
        self.assertEqual((removed["lost_exact"], removed["lost_located_exact"]), (1,0))
        self.assertEqual(removed["withheld_offer"], 1)
        self.assertEqual(c["token"], 1)
        refused = m.base.proposal(example(), [], dict(raw("a"), offer=None, reason="unsupported"))
        self.assertEqual(m.guarded(refused, True)["withheld_offer"], 0)
        self.assertEqual(m.guarded(refused, True)["raw_agree_withheld"], 1)

    def test_corroboration_and_recovery(self):
        for words, name in (([word()], "joint_exact"), ([word(fixture.digits)], "recovery")):
            original = m.base.comparison(example(), words, fixture.truth)
            self.assertEqual(m.compare(example(), words, None, original)["lost_"+name], 1)
        c = m.compare(letter(), [word()], fixture.truth, {})
        self.assertEqual(c["outside_high_agreement"], 1)
        self.assertEqual(c["joint_exact"], 0)

    def test_files(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            name = "scores.f32"
            for val in (0., np.inf):
                path = root/name
                path.write_bytes(np.asarray([val, -1.], dtype="<f4").tobytes())
                path.chmod(0o600)
                doc = dict(n=2, method="local100", files={name:data.digest(path)})
                summary = root/"summary.json"
                pin = data.write(summary, doc)
                summary.chmod(0o600)
                if val == 0:
                    self.assertEqual(s.file_scores(root, pin, dict(n=2), "local").tolist(), [0., -1.])
                else:
                    with self.assertRaises(ValueError):
                        s.file_scores(root, pin, dict(n=2), "local")
                with self.assertRaises(ValueError):
                    s.file_scores(root, pin, dict(n=3), "local")
                summary.unlink()

    def test_launch_order(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"models").mkdir()
            (root/"launches").mkdir(mode=0o700)
            lock = root/"models/models.lock"
            pin = data.write(lock, {})
            lock.chmod(0o600)
            os.utime(lock, (1, 1))
            for label, directory in (("prepare-fit","arrays/fit"), ("local-fit","fit/local"),
                                     ("pooled-fit","fit/pooled")):
                launch = root/"launches"/label
                launch.write_text(f"1970-01-01T00:00:02.123456Z {pin}\n")
                launch.chmod(0o600)
                folder = root/directory
                folder.mkdir(parents=True)
                receipt = folder/"summary.json"
                data.write(receipt, dict(timestamp="1970-01-01T00:00:03+00:00"))
                receipt.chmod(0o600)
            self.assertEqual(len(s.launches(root, "fit", pin)), 3)
            for stamp in (1, 4):
                launch.write_text(f"1970-01-01T00:00:0{stamp}Z {pin}\n")
                with self.assertRaises(ValueError):
                    s.launches(root, "fit", pin)

    def test_complete_panel(self):
        refs, answers, z = [], [], []
        for view, count in m.SIZES.items():
            for i in range(count//2):
                for cap in m.old.CAPTURES:
                    ref = letter(1,cap,i) if view == "letter" else example(view,cap,index=i)
                    refs.append(ref)
                    token = fixture.digits if view in ("digits", "letter") else fixture.truth
                    answer = raw(ref["id"], token)
                    if view not in (*m.old.SINGLE, "letter"):
                        answer.update(reason="unsupported", logits=[-1.,1.], offer=None)
                    answers.append(answer)
                    z.append(int(view == "letter" or view == "digits" and i == 0))
        words = [[word()] for _ in refs]
        streams = {a:{seed:words for seed in m.old.SEEDS} for a in m.base.ARMS}
        scores = dict(local=np.asarray(z, dtype="<f4"), pooled=np.ones(len(z), dtype="<f8"))
        result = m.score(refs, streams, answers, scores, dict(local=0., pooled=1.))
        self.assertEqual(result["primary"]["interval_pp"], [100., 100.])
        self.assertEqual(result["proposals"]["local"]["digits"]["lost_exact"], 2)
        self.assertEqual(result["proposals"]["pooled"]["letter"]["veto"], 0)
        self.assertEqual(result["methods"]["local"]["joint"]["pooled"]["digits"]["lost_recovery"], 6)
        self.assertEqual({k for k,v in result["gates"].items() if not v},
                         {"no_lost_exact_digits", "no_lost_recovery_marks_digits", "no_lost_recovery_joint_digits"})


if __name__ == "__main__":
    unittest.main()
