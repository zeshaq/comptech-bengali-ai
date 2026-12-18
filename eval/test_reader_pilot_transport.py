"""Run with python -IB eval/test_reader_pilot_transport.py in the offline drill environment."""
from dataclasses import replace
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from . import reader_pilot_transport as t
else:
    if sys.flags.isolated:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import reader_pilot_transport as t


READER = Path.home() / "comptech-document-reader"
GATEWAY = Path.home() / ".codex/worktrees/reader-gateway/comptech-ai-gateway"
if not GATEWAY.is_dir():
    GATEWAY = Path.home() / "comptech-ai-gateway"
READY = READER.is_dir() and GATEWAY.is_dir() and all(
    find_spec(name) for name in ("httpx", "httpcore", "starlette", "cryptography", "yaml", "jwt", "h11"))
MARKER = "invented-private-marker"


def crop(i):
    words = [dict(text="০১", script="Bengali", confidence=0.75, bounds=[3, 2, 27, 12]),
             dict(text="AB", script="Latin", confidence=0.625, bounds=[32, 2, 70, 12])]
    line = dict(text="০১ AB", script="Mixed", confidence=0.875, bounds=[2, 1, 73, 14], words=words)
    usage = dict(prompt_tokens=10+i, completion_tokens=3+2*i, total_tokens=13+3*i)
    return t.Crop(4+20*i, 20+20*i, line, usage)


def page(n=5):
    return [crop(i) for i in range(n)]


class SourceTests(unittest.TestCase):
    def test_hidden_fields_and_errors(self):
        item = replace(crop(0), line={MARKER: MARKER}, usage={MARKER: MARKER})
        self.assertNotIn(MARKER, repr(item))
        with self.assertRaises(ValueError) as err:
            t._native(replace(item, line={MARKER: object()}), MARKER, MARKER)
        self.assertNotIn(MARKER, str(err.exception))
        with TemporaryDirectory() as root:
            with self.assertRaises(ValueError) as err:
                t._export(Path(root)/MARKER, t.READER, t._READER_FILES, t.READER_SOURCES, Path(root))
            self.assertNotIn(MARKER, str(err.exception))

    def test_substituted_source_stops_before_import(self):
        with TemporaryDirectory() as tmp, patch.object(subprocess, "check_output", return_value=b"changed"):
            with self.assertRaises(ValueError):
                t._export(READER, t.READER, t._READER_FILES, t.READER_SOURCES, Path(tmp))
            with self.assertRaises(ValueError):
                t._export(GATEWAY, t.GATEWAY, t._GATEWAY_FILES, t.GATEWAY_SOURCES, Path(tmp))


class _PinnedCases:
    """Exercise the real response parsers together in a fresh isolated interpreter."""

    def test_rotations_and_two_callers(self):
        before = self.lab.distinct_ids
        # First word on the second crop. Prepared page is 96 by 120.
        expected = {0: [3, 26, 27, 36], 90: [26, 69, 36, 93],
                    180: [69, 84, 93, 94], 270: [84, 3, 94, 27]}
        for issuer in t.ISSUERS:
            for turn, original in expected.items():
                readings = page()
                data = self.lab.read(issuer, 96, 120, turn, readings)
                self.assertEqual((data["status"], data["stage"]), ("ok", "accepted"))
                self.assertEqual(len(data["lines"]), 5)
                word = data["lines"][1]["words"][0]
                self.assertEqual(word["box"]["bounds"], [3, 26, 27, 36])
                self.assertEqual(word["original_box"]["bounds"], original)
                self.assertEqual(word["original_box"]["copy_version"], "original-v1")
                self.assertEqual(data["lines"][4]["box"]["bounds"], [2, 85, 73, 98])
                self.assertEqual(data["lines"][4]["confidence"], 0.875)
                self.assertEqual((word["text"], word["confidence"]), ("০১", 0.75))
                self.assertEqual(data["attempts"], [
                    dict(line_index=i, stage="accepted", native_usage=c.usage, reader_usage=c.usage)
                    for i, c in enumerate(readings)])
                self.assertEqual(readings, page())
        self.assertEqual(self.lab.distinct_ids-before, 40)

    def test_fourth_crop_fails_without_partial_text(self):
        # Number of usage objects expected on the rejected crop, native then Reader.
        reasons = {"wrong_model": ("native_rejected", 0), "refused": ("refused", 0),
                   "repeat_id": ("headers_rejected", 1), "wrong_revision": ("headers_rejected", 1),
                   "plain": ("content_rejected", 2), "wrong_version": ("content_rejected", 2),
                   "duplicate_inner": ("content_rejected", 2),
                   "native_too_large": ("native_too_large", 0), "rebuilt_too_large": ("rebuilt_too_large", 1)}
        self.assertEqual(set(reasons), set(t.FAULTS)-{None})
        for issuer in t.ISSUERS:
            for fault, (stage, usages) in reasons.items():
                before = self.lab.distinct_ids
                inputs = page()
                inputs[3] = replace(inputs[3], fault=fault)
                inputs[4] = replace(inputs[4], line={MARKER: object()})  # Must never be serialized.
                result = self.lab.read(issuer, 96, 120, 90, inputs)
                self.assertEqual(result["status"], "overflow" if fault.endswith("too_large") else "rejected")
                self.assertEqual(result["stage"], stage)
                self.assertEqual(result["lines"], [])
                expected = [dict(line_index=i, stage="accepted", native_usage=c.usage, reader_usage=c.usage)
                            for i, c in enumerate(inputs[:3])]
                last = dict(line_index=3, stage=stage)
                for key in ("native_usage", "reader_usage")[:usages]:
                    last[key] = inputs[3].usage
                self.assertEqual(result["attempts"], [*expected, last])
                self.assertNotIn(MARKER, json.dumps(result))
                self.assertEqual(self.lab.distinct_ids-before, 3 + int(fault in
                                 {"refused", "wrong_revision", "wrong_version", "plain", "duplicate_inner"}))

    def test_scripted_usage_requires_exact_counts(self):
        item = crop(0)
        bad = [None, {}, dict(item.usage, extra=None), dict(item.usage, total_tokens=1),
               dict(item.usage, prompt_tokens=10.0), dict(item.usage, completion_tokens=-1, total_tokens=9),
               dict(item.usage, prompt_tokens=True, total_tokens=4),
               dict(item.usage, prompt_tokens=2**31-3, total_tokens=2**31)]
        for usage in bad:
            result = self.lab.read("DataMesh", 96, 120, 0, [replace(item, usage=usage)])
            self.assertEqual(result, dict(status="rejected", stage="native_rejected", lines=[],
                                          attempts=[dict(line_index=0, stage="native_rejected")]))
        zero = dict.fromkeys(item.usage, 0)
        result = self.lab.read("DataMesh", 96, 120, 0, [replace(item, usage=zero)])
        self.assertEqual(result["attempts"][0]["reader_usage"], zero)
        self.assertIsNot(result["attempts"][0]["native_usage"], result["attempts"][0]["reader_usage"])

    def test_crop_evidence_rejection_retains_verified_usage(self):
        c = crop(1)
        first, last = c.line["words"]
        for line in (dict(c.line, words=[]), dict(c.line, confidence=True), dict(c.line, confidence=1.1),
                     dict(c.line, bounds=[2, 1, 73, 17]), dict(c.line, bounds=[2, 1, 97, 14]),
                     dict(c.line, unknown=MARKER), dict(c.line, script="Latin"), dict(c.line, text="x\ny"),
                     dict(c.line, words=[dict(first, bounds=[1, 2, 27, 12]), last]),
                     dict(c.line, words=[dict(first, bounds=[3, 2, 3, 12]), last])):
            data = self.lab.read("digidoc", 96, 120, 180, [crop(0), replace(c, line=line)])
            self.assertEqual((data["stage"], data["lines"]), ("content_rejected", []))
            self.assertEqual(data["attempts"][1]["reader_usage"], c.usage)
            self.assertNotIn(MARKER, json.dumps(data))

    def test_line_conflict_retained_for_independent_numeric_audit(self):
        c = crop(0)
        line = dict(c.line, text=c.line["text"]+" ৯")
        data = self.lab.read("digidoc", 96, 120, 0, [replace(c, line=line)])
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["lines"][0]["text"], line["text"])
        self.assertEqual([w["text"] for w in data["lines"][0]["words"]], ["০১", "AB"])

    def test_well_formed_stale_copy_rejected(self):
        from bench.bridge import contract
        from gateway.comptech.reader_body import _fixture_key

        item = replace(crop(0), fault="wrong_version")
        wanted = "contrast-v1-cw270-line-v1-" + "c"*32 + "-0"
        native = json.loads(t._native(item, contract.MODEL, wanted))
        stale = json.loads(native["choices"][0]["message"]["content"])["copy_version"]
        self.assertNotEqual(stale, wanted)
        self.assertEqual(_fixture_key("lab-3", stale, dict(line_index=0)), "contrast-v1-cw270-line-v1-0")
        self.assertEqual(self.lab.read("DataMesh", 96, 120, 270, [item])["stage"], "content_rejected")

    def test_bad_framing_fails_before_usage(self):
        from bench.bridge import contract

        for old, new in ((b"application/json", b"text/plain"), (b"Length: 2", b"Length: 3"),
                         (b"Length: 2", b"Length: 1"), (b"Length: 2", b"Length: 2\r\nContent-Length: 2"),
                         (b"Length: 2", b"Length: 2\r\nContent-Encoding: gzip"),
                         (b"Length: 2", b"Length: 2\r\nX-Comptech-Call-ID: "+b"1"*32)):
            frame = t._Buffer(b"{}", "1"*32, contract.REVISION, False)
            frame.head = frame.head.replace(old, new)
            state = dict(line_index=1)
            with self.assertRaises(contract.GatewayError):
                t._receive(frame, state, set(), t.LIMIT)
            self.assertNotIn("usage", state)

    def test_cumulative_reply_cap_exact_and_one_byte_over(self):
        from bench.bridge import contract
        from gateway.comptech.reader_backend import _completion
        from gateway.comptech.reader_body import decode_reader_json
        from gateway.comptech.reader_route import _response_bytes

        def sized(i, target):
            c = crop(i)
            version = "contrast-v1-line-v1-"+"0"*32+"-"+str(i)
            native = decode_reader_json(t._native(c, contract.MODEL, version))
            original = _response_bytes(contract.MODEL, _completion(native, contract.MODEL))
            padding = target - len(original)
            self.assertGreater(padding, 0)
            return replace(c, line=dict(c.line, text=c.line["text"]+" "*padding))

        part = 65536
        items = [sized(i, part) for i in range(4)]
        exact = self.lab.read("digidoc", 96, 120, 0, items)
        self.assertEqual((exact["status"], len(exact["lines"])), ("ok", 4))
        over = self.lab.read("digidoc", 96, 120, 0, [*items[:3], sized(3, part+1)])
        self.assertEqual((over["status"], over["stage"], over["lines"]), ("overflow", "page_too_large", []))
        self.assertEqual(over["attempts"][3], dict(line_index=3, stage="page_too_large", native_usage=crop(3).usage))
        exhausted = self.lab.read("digidoc", 96, 120, 0, [*items, crop(4)])
        self.assertEqual((exhausted["status"], exhausted["stage"], exhausted["lines"]),
                         ("overflow", "page_exhausted", []))
        self.assertEqual(exhausted["attempts"], exact["attempts"])

    def test_invalid_scenario_never_advances(self):
        before = self.lab.distinct_ids
        for issuer, w, h, turn, parts in (
                ("unknown", 96, 120, 90, page()), ("digidoc", True, 120, 90, page()),
                ("digidoc", 96, 120, False, page()), ("digidoc", 96, 120, 45, page()),
                ("DataMesh", 4097, 120, 180, page()), ("digidoc", 2001, 1000, 90, page()),
                ("DataMesh", 96, 120, 180, []), ("digidoc", 96, 700, 90, page(33)),
                ("DataMesh", 96, 99, 180, page()), ("digidoc", 96, 120, 90, [crop(1), crop(0)]),
                ("DataMesh", 96, 120, 270, [replace(crop(0), top=True)]),
                ("digidoc", 96, 120, 90, [replace(crop(0), fault="repeat_id")]),
                ("digidoc", 96, 120, 90, [replace(crop(0), fault=MARKER)])):
            with self.assertRaises(ValueError):
                self.lab.read(issuer, w, h, turn, parts)
        self.assertEqual(self.lab.distinct_ids, before)
        full = self.lab.read("digidoc", 96, 640, 270, page(32))
        self.assertEqual((full["status"], len(full["lines"])), ("ok", 32))

    def test_source_identity_and_scope(self):
        from bench.pilot import evaluate, roster_digest
        self.assertTrue(callable(evaluate) and callable(roster_digest))
        with self.assertRaises(PermissionError):
            sys.audit("socket.synthetic_guard_check")
        with self.assertRaises(ValueError), t.isolated(READER, GATEWAY):
            self.fail("Nested import permitted")


if __name__ == "__main__" and sys.flags.isolated and sys.dont_write_bytecode:
    class PinnedCases(_PinnedCases, unittest.TestCase):
        pass

    with t.isolated(READER, GATEWAY) as PinnedCases.lab:
        unittest.main()
else:
    @unittest.skipUnless(READY, "Requires pinned local clones and the offline drill environment")
    class IsolatedReplay(unittest.TestCase):
        def test_isolated_cases(self):
            result = subprocess.run([sys.executable, "-IB", Path(__file__).resolve()], timeout=30,
                                    env={"HOME": str(Path.home()), "PATH": os.defpath},
                                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.assertEqual(result.returncode, 0)
            self.assertEqual(result.stdout, b"")
            self.assertNotIn(MARKER.encode(), result.stderr)

    if __name__ == "__main__":
        unittest.main()
