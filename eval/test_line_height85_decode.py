"""Bind all twelve synthetic paths per line and detect reordered or mismatched receipts."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from . import line_height85_decode as d
else:
    import line_height85_decode as d


def fixture():
    return [dict(bucket=w,slot=j,raw={k:[1,4] for k in d.replay.KEYS}) for w,j in d.SLOTS]


class Replay(unittest.TestCase):
    def test_marker_identity(self):
        rows = fixture()
        before = d.old.predictions(rows,"beam_lm")
        self.assertEqual(sum(d.markers(rows).values()),0)
        rows[0]["raw"]["beam_lm"] = [162,163,164,164]
        self.assertEqual(d.markers(rows)["beam_lm"],4)
        marked = d.old.predictions(rows,"beam_lm")
        rows[0]["raw"]["beam_lm"] = d.replay.order.logical([162,163,164,164])[0]
        self.assertNotEqual(marked,before)
        self.assertEqual(marked,d.old.predictions(rows,"beam_lm"))
        self.assertEqual(sum(d.markers(rows).values()),0)

    def test_incomplete_raw(self):
        rows = fixture()
        for bad in (rows[:-1],rows[::-1],[rows[0]]+rows[:-1]):
            with self.assertRaises(ValueError):
                d.markers(bad)
        for ids in ([True],[0],[165],["1"],[1]*129):
            rows[0]["raw"]["beam-1218"] = ids
            with self.assertRaises(ValueError):
                d.markers(rows)
        del rows[0]["raw"]["beam-1218"]
        with self.assertRaises(ValueError):
            d.markers(rows)

    def test_bound_files(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        folder = root/"native/uniform"
        folder.mkdir(parents=True)
        rows = fixture()
        save = d.old.save
        files = dict(traces=save(folder/"traces.jsonl",d.replay.serialize(rows)))
        for name,k in d.old.NAMES.items():
            files[name] = save(folder/(name+".jsonl"),d.old.predictions(rows,k))
        doc = dict(observations={f"uniform-{s}":{"files":{"predictions.jsonl":files[f"greedy-{s}"]}}
                                for s in d.study.SEEDS})
        report = dict(pin="p",run="r",arm="uniform",engine="native",n=702,paths=8424,seconds=.1,
                      files=files,prior=d.old.PRIOR,markers=d.markers(rows))
        pin = save(folder/"summary.json",d.encode(report))
        def verify():
            return d.record(root,"uniform","native",pin,doc,"p","r")
        self.assertEqual(verify(),dict(summary=pin,**report))
        doc["observations"]["uniform-1219"]["files"]["predictions.jsonl"] = "other"
        with self.assertRaises(ValueError):
            verify()
        doc["observations"]["uniform-1219"]["files"]["predictions.jsonl"] = files["greedy-1219"]
        (folder/"prior.jsonl").write_bytes(b"")
        with self.assertRaises(ValueError):
            verify()

    def test_sources(self):
        self.assertTrue(all(d.digest(Path(m.__file__)) == pin for m,pin in d.SCRIPTS.items()))
        self.assertEqual(set(d.old.NAMES),set(d.metrics.METHODS))
        self.assertEqual(d.digest(d.seal.prior.CODE/"emit_height85.py"),d.OBSERVER)


if __name__ == "__main__":
    unittest.main()
