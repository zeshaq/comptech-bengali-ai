"""Invented evidence only. Execute with the offline drill Python -IB to include pinned parser checks."""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from itertools import product
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from . import reader_role99 as r, reader_role99_metrics as m
else:
    if sys.flags.isolated:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import reader_role99 as r
    import reader_role99_metrics as m


class Structure(unittest.TestCase):
    def test_roles_and_spelling(self):
        self.assertEqual([r.spelling("42.75", s) for s in ("ascii", "bangla", "alternating")],
                         ["42.75", "৪২.৭৫", "4২.7৫"])
        for language, revision in product(("en", "bn"), ("A", "B")):
            plain, bounded = [r.template(language, revision, arm) for arm in r.ARMS]
            self.assertEqual(plain["tables"], bounded["tables"])
            first, second = (0, 64) if revision == "A" else (64, 0)
            for top, a, b in zip((first, second), plain["fields"], bounded["fields"], strict=True):
                self.assertEqual(dict(a, bounds=[0, top, 320, top+64]), b)
                self.assertTrue(a["labels"][0].endswith(":"))

    def test_matching_is_by_original_occurrence(self):
        before = dict.fromkeys(m.OUTCOMES, {0})
        after = dict.fromkeys(m.OUTCOMES, {1})
        changes = m.transitions(before, after)
        self.assertEqual([changes["wrong_owner_unlinked_"+s] for s in ("lost", "new", "retained")], [1, 1, 0])

    def test_discrepancy_suppresses_pooling(self):
        contexts = tuple(product(r.TURNS, r.ISSUERS))

        def fake():
            for i, condition, (turn, caller) in product(range(24), r.CONDITIONS, contexts):
                source = dict(id=str(i), relation="distinct" if i < 12 else "equal", script="ascii")
                stage = "native_rejected"
                if (i, condition, turn, caller) == (7, "words_only", 90, "DataMesh"):
                    stage = "content_rejected"
                response = dict(status="rejected", stage=stage, attempts=[dict(stage=stage)], lines=[])
                yield source, dict(id=source["id"], condition=condition, turn=turn, issuer=caller,
                                   response=response, reports={})

        out = m.summary(fake(), "a"*64, r.ARMS, r.CONDITIONS, contexts)
        self.assertIsNone(out["primary"])
        self.assertIsNone(out["decision"])
        self.assertEqual(out["comparisons"], 672)
        difference, = out["discrepancies"]
        self.assertEqual([difference[k] for k in ("page", "condition", "turn", "issuer")],
                         [7, "words_only", 90, "DataMesh"])
        self.assertEqual(out["transport"]["unattempted"], 768)

    def test_seal_and_overwrite(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)/"private"
            pin = r.write(dest, b"synthetic")
            self.assertEqual(r.frozen(dest, pin), b"synthetic")
            with self.assertRaises(FileExistsError):
                r.write(dest, b"synthetic")
            with self.assertRaises(ValueError):
                r.frozen(dest, "a"*64)
            other = Path(tmp)/"link"
            other.symlink_to(dest)
            with self.assertRaises(ValueError):
                r.frozen(other, pin)


class _Pinned:
    @classmethod
    def setUpClass(cls):
        r.identity()
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.lab = stack.enter_context(r.transport.isolated(*cls.repos))
        cls.ext = stack.enter_context(r.extraction.isolated(*cls.repos))
        cls.sources = list(r.panel())
        cls.frames = list(r.frames(cls.sources, cls.ext.engine))
        cls.examples = {}
        for idx, turn, condition in product((0, 1), r.TURNS, r.CONDITIONS):
            source = cls.sources[idx]
            frame = cls.frames[idx*4+turn//90]
            crops = tuple(r.scripts(source, frame, condition))
            response = r.read(cls.lab, frame, condition, "digidoc", crops)
            r.validate_reply(source, frame, crops, response)
            reports = r.review(cls.ext, source, frame, response)
            cls.examples[idx, turn, condition] = dict(response=response, reports=reports)

    def test_complete_factorial_and_input_pins(self):
        for key, raw in {"sources.jsonl": b"".join(map(r.encode, self.sources)),
                         "templates.json": r.encode(r.templates()),
                         "frames.jsonl": b"".join(map(r.encode, self.frames))}.items():
            self.assertEqual(r.digest(raw), r.INPUTS[key])
        self.assertEqual(len(list(r.cases(self.sources, self.frames))), 768)
        with self.assertRaises(PermissionError):
            sys.audit("socket.offline_test")

    def test_perturb_only_requested_channels(self):
        for index, source in enumerate(self.sources):
            frame = self.frames[index*4]
            original = [row["words"][0]["text"] for row in source["rows"]]
            amounts = [row["words"][1]["text"] for row in source["rows"]]
            baseline = list(r.scripts(source, frame, "faithful"))
            for cond in r.CONDITIONS:
                for i, crop in enumerate(r.scripts(source, frame, cond)):
                    expected = deepcopy(baseline[i])
                    if cond in ("both", "line_only"):
                        expected.line["text"] = original[1-i]+" "+amounts[i]
                    if cond in ("both", "words_only"):
                        expected.line["words"][0]["text"] = original[1-i]
                    self.assertEqual(expected, crop)
                    for token in [crop.line, *crop.line["words"]]:
                        self.assertEqual(token["confidence"], .999)

    def test_version_source_and_orientation_binding(self):
        for change in ("turn", "png", "version"):
            frame = deepcopy(self.frames[1])
            if change == "turn":
                frame[change] = 270
            elif change == "png":
                frame["bands"][0]["png"] = frame["bands"][1]["png"]
            else:
                frame["bands"][0]["version"] = frame["bands"][1]["version"]
            with self.assertRaises(ValueError):
                r.validate_frame(self.sources[0], frame)

    def test_response_mutations(self):
        source, frame = self.sources[0], self.frames[1]
        crops = tuple(r.scripts(source, frame, "both"))
        for key in ("original_box", "box", "confidence", "native", "reader_usage"):
            result = deepcopy(self.examples[0, 90, "both"]["response"])
            word = result["lines"][0]["words"][1]
            if key in ("original_box", "box"):
                word[key]["bounds"][0] += 1
            elif key == "confidence":
                word[key] = .998
            elif key == "native":
                result["attempts"][0][key] += " "
            else:
                result["attempts"][0][key]["total_tokens"] += 1
            with self.assertRaises(ValueError):
                r.validate_reply(source, frame, crops, result)

    def test_partial_page_discard(self):
        frame, page = self.frames[0], self.sources[0]
        a, b = r.scripts(page, frame, "faithful")
        crops = (a, replace(b, fault="wrong_version"))
        result = r.read(self.lab, frame, "faithful", "DataMesh", crops)
        self.assertEqual(result["stage"], "content_rejected")
        self.assertEqual(result["lines"], [])
        self.assertEqual(r.review(self.ext, page, frame, result), {})
        self.assertEqual([a["stage"] for a in result["attempts"]], ["accepted", "content_rejected"])
        r.validate_reply(page, frame, crops, result)
        result["lines"] = [a.line]
        with self.assertRaises(ValueError):
            r.validate_reply(page, frame, crops, result)

    def test_equal_values_still_have_two_owners(self):
        for i, turn in product((0, 1), r.TURNS):
            row = self.examples[i, turn, "both"]
            stats, events = m.result(self.sources[i], row, "labels")
            self.assertEqual(events["wrong_owner"], {0, 1})
            self.assertEqual(stats["wrong_owner_same_literal"], i*2)
            self.assertEqual((stats["anchor_identity"], stats["value_identity"]), (0, 0))
            self.assertEqual(m.signature(row), m.signature(self.examples[i, 0, "both"]))

    def test_links_and_amount_absence(self):
        for mode in ("anchor", "value", "id", "inline"):
            row = deepcopy(self.examples[0, 0, "both"])
            report = row["reports"]["labels"]
            field = report["extraction"]["fields"][0]
            if mode == "inline":
                field["issues"].append("test")
            else:
                report["issues"].append(dict(code="test", field_id="paid" if mode == "id" else None,
                                             refs=[] if mode == "id" else [[1, int(mode == "value")]],
                                             box=None, cell_id=None))
            report["amount_checks"]["items"] = []
            stats, events = m.result(self.sources[0], row, "labels")
            self.assertEqual(stats["wrong_owner_not_comparable"], 2)
            self.assertEqual(stats["anchor_only"], int(mode == "anchor"))
            self.assertEqual(events["wrong_owner_unlinked"], {0, 1} if mode == "anchor" else {0})
            self.assertNotEqual(m.signature(row), m.signature(self.examples[0, 0, "both"]))

    def test_missing_duplicate_and_inconclusive(self):
        row = deepcopy(self.examples[0, 0, "line_only"])
        a, b = row["reports"]["labels"]["extraction"]["fields"]
        for key in ("words", "text", "box"):
            b[key] = a[key]
        stats, _ = m.result(self.sources[0], row, "labels")
        self.assertEqual((stats["missing_value"], stats["duplicate_value"]), (1, 1))
        row = deepcopy(self.examples[0, 0, "both"])
        item = row["reports"]["labels"]["amount_checks"]["items"][0]
        item.update(status="inconclusive", reason="ambiguous")
        stats, _ = m.result(self.sources[0], row, "labels")
        self.assertEqual(stats["wrong_owner_inconclusive"], 1)
        self.assertEqual(stats["wrong_owner_not_comparable"], 1)
        row["reports"]["labels"] = None
        stats, _ = m.result(self.sources[0], row, "labels")
        self.assertEqual((stats["review_missing"], stats["status_unavailable"]), (1, 2))

    def test_evidence_and_comparison_rebinding(self):
        for key in ("confidence", "amount", "box", "index"):
            row = deepcopy(self.examples[1, 0, "both"])
            report = row["reports"]["labels"]
            word = report["extraction"]["fields"][0]["words"][0]
            if key == "amount":
                report["amount_checks"]["items"][0]["line_index"] = 0
            elif key == "index":
                word["line_index"] = False
            elif key == "box":
                word["box"]["bounds"][0] += 1
            else:
                word["confidence"] = .995
            with self.assertRaises(ValueError):
                m.result(self.sources[1], row, "labels")


if __name__ == "__main__":
    if sys.flags.isolated and sys.dont_write_bytecode:
        class Pinned(_Pinned, unittest.TestCase):
            repos = (Path.home()/"comptech-document-reader", Path.home()/"comptech-ai-gateway")

    unittest.main()
