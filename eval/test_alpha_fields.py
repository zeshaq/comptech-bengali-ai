"""Synthetic checks only. Never open a prior data split or model output."""
import copy
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if __package__:
    from . import alpha_fields as af
else:
    import alpha_fields as af


def empty_guard():
    return {k: set() for k in ("values", "families", "labels", "images", "words")}


class Panel(unittest.TestCase):
    def test_opaque_guards(self):
        self.assertEqual(af.key(af.encode(af.tracking.PINS)), af.HISTORY)
        self.assertEqual(af.values("০P02M৫"), {af.key("0025"), af.key("25")})
        self.assertEqual(af.family("০P02M৫"), af.key("#25"))
        self.assertEqual(af.family("aBcD"), af.key("abcd"))
        self.assertEqual([af.in_band(f"{k:02x}"+"0"*62) for k in (127,128,159,160)],
                         [False, True, True, False])
        for k, h in (("labels", af.key("a0")), ("values", af.key("0")), ("words", af.key("A০")),
                     ("families", af.key("#0"))):
            pool = empty_guard()
            pool[k].add(h)
            self.assertFalse(af.allowed("a০", pool))
        self.assertFalse(af.accept(["Abcd", "ABCD"], empty_guard()))

    def test_design_without_prior_data(self):
        examples = af.plan(empty_guard())
        rows = []
        for meta, labels, slots in examples:
            views = af.VIEWS[meta["kind"]]
            counts = (0, 1, 2, 4) if meta["kind"] == "code" else (1, 1)
            for view, text, n in zip(views, labels, counts, strict=True):
                rows.append(dict(**meta, label=text, words=[dict(text=text)], blank=False,
                                 image_sha256=af.key(view+text), slots=list(slots[:n]), view=view,
                                 width=100, height=30))
        totals, inventory = af.ledger(rows, empty_guard())
        self.assertEqual(totals, dict(code=1248, latin=312, repeated_letter=624, leading=192))
        self.assertEqual(len(inventory["values"]), 5760)
        self.assertEqual(Counter(r["face"] for r in rows), {k: 702 for k in af.FACES})
        self.assertEqual(Counter((r["size"], r["ink"]) for r in rows), {k: 1404 for k in af.STYLES})
        rows[-1]["slots"] = [99]
        with self.assertRaises(ValueError):
            af.ledger(rows, empty_guard())

    def test_real_raster_and_anonymity(self):
        af.preflight()
        with TemporaryDirectory() as folder:
            path = Path(folder)
            for face in af.FACES:
                meta = dict(kind="latin", group=af.key(face), ink=120, size=23, face=face)
                payload = list(af.render_group(meta, ("WTeaAV", "WPeaAV"), (1,)))
                self.assertEqual(len(payload), 2)
                for row, info, raw in payload:
                    self.assertEqual(info.keys(), af.ink.KEYS)
                    (path/info["img"]).write_bytes(raw)
                    pixels = af.ink.load_image(path, info)
                    y, x = np.where(pixels != pixels.max())
                    self.assertEqual(row["words"][0]["box"], [x.min(), y.min(), x.max()+1, y.max()+1])


class Ratings(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.refs, self.ok = [], []
        for group in ("r", "g"):
            for kind, labels, edits in (("code", ("12০৪", "X2০৪", "X2A৪", "XZAX"),
                                          ([], [0], [0, 2], [0, 2, 1, 3])),
                                         ("latin", ("hAn", "hEn"), ([1], [1]))):
                for view, label, slots in zip(af.VIEWS[kind], labels, edits, strict=True):
                    pin = af.key(group+view)
                    info = dict(id=pin, image_sha256=pin, img=pin+".png", width=30, height=16)
                    word = dict(text=label, box=[0, 0, 20, 10])
                    item = dict(info, group=group+kind, kind=kind, view=view, slots=slots,
                                label=label, words=[word])
                    self.refs.append(item)
                    self.ok.append(dict(info, words=[dict(word, score=0.25)]))

    def save(self, data, name="pred"):
        p = Path(self.folder.name)/name
        p.write_bytes(af.lines(map(af.encode, data)))
        return p

    def test_signed_changes_and_group_units(self):
        old = copy.deepcopy(self.ok)
        new = copy.deepcopy(self.ok)
        old[2]["words"][0]["text"] = "0"
        new[8]["words"][0]["text"] = "1"
        new[10]["words"][0]["text"] = "h0n"
        new[1]["words"][0]["text"] = "12০৪"
        old[1]["words"][0]["text"] = "88"
        new[0]["words"][0]["score"] = .999
        right, left = self.save(new), self.save(old, "base")
        delta = af.paired_vectors(self.refs, right, left)
        self.assertEqual(af.groups(self.refs, "code"), ["gcode", "rcode"])
        self.assertEqual(delta["two"]["exact"].tolist(), [-1, 1])
        self.assertEqual(delta["multi"]["exact"].tolist(), [-1, 1])
        self.assertEqual(delta["one"]["changed_wrong"].tolist(), [False, True])
        self.assertFalse(delta["number"]["changed"].any())
        report = af.score(self.refs, right, baseline=left)
        self.assertEqual(report["paired"]["two"]["exact"], dict(added=1, lost=1, mean_pp=0.))
        self.assertEqual(report["counts"]["one"]["letter_to_digit"], 1)
        self.assertEqual(report["counts"]["a"]["digit_intrusion"], 1)
        self.assertEqual(report["counts"]["code"]["exact"], 0)
        self.assertEqual(report["changes"]["multi"]["changed"], 2)

    def test_exact_script_and_geometry(self):
        data = copy.deepcopy(self.ok)
        data[0]["words"][0].update(box=[0, 0, 10, 10], text="1204")
        data[1]["words"][0]["box"] = [0, 0, 9, 10]
        data[2]["words"] = []
        data[3]["words"][0]["text"] = ""
        data[6]["words"][0]["text"] = "124"
        data[7]["words"][0]["text"] = "x20৪"
        result = af.score(self.refs, self.save(data))["counts"]
        self.assertEqual(result["number"]["value"], 1)
        self.assertEqual(result["number"]["script_only"], 1)
        self.assertEqual(result["number"]["exact"], 0)
        self.assertEqual(result["one"]["misplaced"], 1)
        self.assertEqual(result["one"]["value"], 0)
        self.assertEqual(result["two"]["no_box"], 1)
        self.assertEqual(result["four"]["empty"], 1)

    def test_reject_malformed_and_unpaired(self):
        for rows in (self.ok[:-1], self.ok + self.ok[:1], self.ok[::-1]):
            with self.assertRaises(ValueError):
                af.score(self.refs, self.save(rows))
        for value in ("true", "1.0000000000000001", "-1e-999", "NaN", '"0.9"', '1,"score":1'):
            path = self.save(self.ok)
            path.write_text(path.read_text().replace('"score":0.25', '"score":'+value, 1))
            with self.assertRaises(ValueError):
                af.score(self.refs, path)
        self.ok[0]["words"] *= 2
        with self.assertRaises(ValueError):
            af.score(self.refs, self.save(self.ok))


if __name__ == "__main__":
    unittest.main()
