"""Test study 92 using invented evidence only. Run with python3 -IB."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

if __package__:
    from . import reader_fields92_metrics as m, test_reader_fields92_adapter as sample
else:
    if sys.flags.isolated:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import reader_fields92_metrics as m
    import test_reader_fields92_adapter as sample


def synthetic(lab, turn):
    copy, pixels, parts = sample.fixture(lab, turn)
    lookup = {p["item"]["id"]: (p["item"], p["obs"], p["scores"]) for p in parts}
    bands, gold = [], []
    roles, reference = [], {}
    source = ""
    for (role, name), p in zip(m.ROLES.items(), parts, strict=True):
        item, y = p["item"], p["top"]
        bands.append(dict(id=item["id"], bounds=[0, y, item["width"], y+item["height"]],
                          crop_version=p["crop_version"]))
        words = []
        for w in p["obs"]["words"]:
            x, top, u, v = w["box"]
            box = m.old.turn_box([x, top+y, u, v+y], turn, copy["width"], copy["height"])
            words.append(dict(text=w["text"], box=box))
        gold.append(dict(words=words))
        value = words[-1]["text"]
        reference[name] = value
        roles.append(dict(field=name, role=role, first=len(words)-1, stop=len(words),
                          start=len(source), end=len(source)+len(value)))
        source += value+"\n"
    doc = dict(id="invented", roles=roles, reference=reference, source=source)
    page = dict(id=doc["id"], copy=copy, clockwise=turn, bands=bands, gold=gold)
    return doc, page, pixels, lookup


class Scoring(unittest.TestCase):
    def test_conversions(self):
        self.assertEqual(m.normalized("receipt_number", "০04০"), "0040")
        for text in ("৳৪,৫৬৭.০৯", "Tk 4,567.09", "BDT ৪৫৬৭.09", "4567.09 টাকা"):
            self.assertEqual(m.normalized("grand_total", text), "4567.09")
        for text in ("03-04-2031", "০৩/০৪/২০৩১", "2031-04-03", "03.04.2031"):
            self.assertEqual(m.normalized("issue_date", text), "2031-04-03")

    def test_links(self):
        item = dict(id="grand_total", issues=[])
        def link(field_id, refs):
            issue = dict(field_id=field_id, refs=refs, code="invented")
            return m.links(item, [(1, 2)], [(1, 0)], [issue])
        self.assertEqual(link("grand_total", [])["linked"], 1)
        self.assertEqual(link("grand_total", [[1, 0]])["linked"], 1)
        self.assertEqual(link(None, [[1, 0]])["linked"], 0)
        self.assertEqual(link(None, [[1, 0]])["anchor_only"], 1)
        self.assertEqual(link(None, [[1, 1]])["unrelated"], 1)
        self.assertEqual(link(None, [[1, 1], [1, 2]])["value_ref_only"], 1)

    def test_field(self):
        role = "receipt_number"
        word = dict(text="০০১", confidence=.9, box={"bounds": [0, 0, 10, 20]}, script="bn")
        lines = [dict(confidence=.7, words=[word])]
        field = dict(id=role, status="observed", text=word["text"], normalized="001", anchors=[], issues=[],
                     words=[dict(word, line_confidence=.7, line_index=0, word_index=0)])
        ref = dict(text="০০১", normalized="001", anchors=[], words=[(0, 0)])
        def result(r, target=(0, 0), issues=()):
            return m.field_result(role, r, field, lines, {(0, 0): target}, {(0, 0)}, issues)
        self.assertEqual(result(ref)["correct_unlinked"], 1)
        self.assertEqual(result(None)["absent_observed"], 1)
        self.assertEqual(result(None)["wrong_unlinked"], 1)
        self.assertEqual(result(ref, (1, 0))["wrong_unlinked"], 1)
        issue = dict(field_id=None, code="change", refs=[[0, 0]])
        self.assertEqual(result(ref, (1, 0), [issue])["wrong_linked"], 1)
        field["normalized"] = "1"
        self.assertEqual(result(ref)["wrong_normalized"], 1)
        field["status"], field["normalized"] = "ambiguous", None
        self.assertEqual(result(ref)["raw_unobserved"], 1)
        field["words"][0]["confidence"] = .91
        with self.assertRaises(ValueError):
            result(ref)

    def test_all_pages_rejected(self):
        docs, pages, rows = [], [], []
        for i in range(96):
            pair = i//2
            kind = m.old.KINDS[pair//12]
            focus = list(m.ROLES)[pair%3]
            doc = dict(id=str(i), kind=kind, pair=pair, member="AB"[i%2], focus=m.ROLES[focus],
                       reference={}, source="", roles=[])
            gold = []
            for (role, name), value in zip(m.ROLES.items(), ("0", "৳0.00", "03/04/2031"), strict=True):
                absent = role == focus and (kind == "absent" or (kind == "role" and i%2))
                doc["reference"][name] = None if absent else value
                doc["roles"].append(dict(role=role, field=None if absent else name, first=1, stop=2,
                                         start=len(doc["source"]), end=len(doc["source"])+len(value)))
                doc["source"] += value+"\n"
                gold.append(dict(words=[dict(text="x", box=[1, 1, 4, 5]),
                                        dict(text=value, box=[8, 1, 15, 5])]))
            doc["roles"].extend([dict(field=None)]*5)
            docs.append(doc)
            pages.append(dict(id=doc["id"], gold=gold+[dict(words=[dict(text="x",box=[1,1,4,5])]*5)]*5))
            rows.append(dict(id=doc["id"], lines=[], reports={}, rejected={"empty_word": 2}))
        result = m.summary(docs, pages, rows, {})
        self.assertEqual(result["crops"]["refused"], 192)
        self.assertEqual(result["crops"]["discarded"], 576)
        self.assertEqual(result["methods"]["enabled"]["pairs"]["complete"], 0)
        self.assertEqual(result["methods"]["disabled"]["fields"]["unobserved_present"], 252)

    @unittest.skipUnless(sample.READER.is_dir() and sample.GATEWAY.is_dir(), "Needs pinned local sources")
    def test_full_page(self):
        with m.adapter.isolated(sample.READER, sample.GATEWAY) as lab:
            for turn in (0, 90, 180, 270):
                doc, page, pixels, lookup = synthetic(lab, turn)
                row = m.audit.transfer(lab, page, pixels, lookup)
                m.verify_placements(page, row, lookup)
                refs = m.references(doc, page)
                matched, exact = m.assignment(page["gold"], row["lines"])
                self.assertEqual(len(matched), 8)
                for arm in m.CONDITIONS:
                    fields, result = m.page_result(refs, row, arm, matched, exact)
                    self.assertEqual(sum(f["correct"] for f in fields.values()), 3)
                    self.assertEqual(result["complete"], 1)
                swap = deepcopy(row)
                swap["lines"][1]["words"][1]["confidence"] = .125
                with self.assertRaises(ValueError):
                    m.verify_placements(page, swap, lookup)
            doc, page, pixels, lookup = synthetic(lab, 0)
            lookup[page["bands"][1]["id"]][1]["words"][-1]["text"] = ""
            row = m.audit.transfer(lab, page, pixels, lookup)
            self.assertEqual(row["rejected"], {"empty_word": 1})
            m.verify_placements(page, row, lookup)
            fields, result = m.page_result(m.references(doc, page), row, "enabled", {}, set())
            self.assertFalse(result["complete"])
            self.assertEqual(sum(f["unobserved_present"] for f in fields.values()), 3)


if __name__ == "__main__":
    unittest.main()
