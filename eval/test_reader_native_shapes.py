"""Only invented payloads. The replay reads source files from pinned local Git objects."""
from collections import Counter
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
import unittest

import reader_native_shapes as shapes

PROGRAM = Path(__file__).with_name("reader_native_shapes.py").resolve()
READER = Path.home() / "comptech-document-reader"
GATEWAY = Path.home() / "comptech-ai-gateway"
MARKER = "not-for-output-৮২-α"


def dump(value):
    return json.dumps(value, ensure_ascii=False).encode()


def process(*args, data=b""):
    return subprocess.run([sys.executable, "-IB", PROGRAM, *args], input=data,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)


class ShapeInventory(unittest.TestCase):
    def test_absent_null_and_types_by_parent(self):
        rows = [dict(data=[dict(id=MARKER, created=0), dict(id=MARKER, created=None)]),
                dict(data=[dict(created=True)]), dict(data=None), {}]
        result = shapes.inventory("models", list(map(dump, rows)))
        p = result["fields"]
        self.assertEqual(p["$.data"], {"array": 2, "null": 1, "present": 3, "absent": 1})
        self.assertEqual(p["$.data[]"], {"object": 3, "present": 3})
        self.assertEqual(p["$.data[].id"], {"string": 2, "present": 2, "absent": 1})
        self.assertEqual(p["$.data[].created"], {"present": 3, "integer": 1, "boolean": 1, "null": 1})
        self.assertEqual(p["$.data[].parent"], {"absent": 3})

    def test_usage_alone_and_inside_chat(self):
        usage = dict(prompt_tokens=5, completion_tokens=2.0, total_tokens=True,
                     prompt_tokens_details=None, completion_tokens_details=dict(reasoning_tokens=777))
        separate = shapes.inventory("usage", dump(usage))
        embedded = shapes.inventory("chat", dump(dict(usage=usage)))
        self.assertEqual(separate["fields"]["$.total_tokens"], {"boolean": 1, "present": 1})
        self.assertEqual(separate["fields"]["$.completion_tokens"], {"number": 1, "present": 1})
        for path, counts in separate["fields"].items():
            self.assertEqual(embedded["fields"]["$.usage" + path[1:]], counts)
        self.assertNotIn("777", json.dumps(embedded))

    def test_dynamic_keys_hidden_and_repeated_unknowns_counted(self):
        def response(s):
            # The same name at an unreviewed level cannot create a path.
            msg = {"role": s, "content": json.dumps({s: s}), "model": s, s: {s: s}}
            return {"model": s, "id": s, "choices": [{"message": msg}] * 2,
                    "usage": {"prompt_tokens_details": {s: s}}, "error": {s: s}, s: s}

        raw = dump(response(MARKER))
        result = shapes.inventory("chat", raw)
        self.assertEqual(result["unknown"], {"$": 1, "$.choices[].message": 4, "$.usage.prompt_tokens_details": 1})
        self.assertEqual(result, shapes.inventory("chat", dump(response("different"))))
        self.assertNotIn(MARKER.encode(), dump(result))
        self.assertNotIn("not-for-output", json.dumps(result))

    def test_size_bad_utf8_duplicate_nonfinite_and_depth(self):
        ok = b"{}".ljust(shapes.LIMIT, b" ")
        bad = [ok + b" ", b"[]", b'{"v":{"k":0,"k":1}}', b'{"x":"\xff"}',
               b'{"x":"\\ud800"}', b'{"\\udfff":{}}', b'{"x":1e999}', b'{"x":NaN}',
               b'{"x":Infinity}', b'{"x":' + b"[" * 32 + b"]" * 32 + b"}", b'{"x":' + b"[" * 1200 + b"]" * 1200 + b"}"]
        result = shapes.inventory("chat", [ok, b"{}", *bad])
        self.assertEqual(result["invalid"], len(bad))
        self.assertEqual(result["fields"]["$"], {"object": 2, "present": 2})
        self.assertEqual(result["fields"]["$.choices"], {"absent": 2})
        self.assertRaises(ValueError, shapes.inventory, MARKER, ok)
        self.assertRaises(ValueError, shapes.inventory, "chat", dict(secret=MARKER))

    def test_no_error_or_stdin_echo(self):
        for raw in (MARKER.encode(), dump({MARKER: MARKER})[:-1], b'{"x":0,"x":1}'):
            out = process("inventory", "chat", data=raw)
            self.assertEqual(out.returncode, 2)
            self.assertEqual(json.loads(out.stdout)["invalid"], 1)
            self.assertEqual(out.stderr, b"")
            self.assertNotIn(b"not-for-output", out.stdout)
        for args in [("inventory", MARKER), ("replay", "/" + MARKER, "/" + MARKER)]:
            out = process(*args)
            self.assertNotEqual(out.returncode, 0)
            self.assertNotIn(b"not-for-output", out.stdout + out.stderr)
            self.assertNotIn(b"Traceback", out.stderr)

    def test_cli_returns_shapes_only(self):
        raw = dump({"choices": [{"message": {"content": MARKER, MARKER: True}}], "id": MARKER})
        out = process("inventory", "chat", data=raw)
        self.assertEqual((out.returncode, out.stderr), (0, b""))
        self.assertNotIn(b"not-for-output", out.stdout)
        self.assertEqual(json.loads(out.stdout), shapes.inventory("chat", raw))


@unittest.skipUnless(READER.is_dir() and GATEWAY.is_dir() and
                     all(find_spec(p) for p in ("httpx", "httpcore", "starlette", "cryptography")),
                     "requires both pinned clones and the offline drill environment")
class PinnedReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        out = process("replay", READER, GATEWAY)
        if out.returncode or out.stderr or shapes._CANARY.encode() in out.stdout:
            raise AssertionError("Check isolated replay and archived dependencies")
        cls.report = json.loads(out.stdout)

    def test_cardinality_and_native_contract(self):
        data = self.report
        self.assertIs(data["synthetic_only"], True)
        self.assertEqual((data["reader"], data["gateway"]), (shapes.READER, shapes.GATEWAY))
        self.assertEqual(len(data["readiness"]), 11)
        self.assertEqual([k for k, v in data["readiness"].items() if v], ["minimal"])
        self.assertEqual(data["stages"], dict(accepted=3, content_rejected=9, native_rejected=22,
                                               rebuilt_too_large=1))
        self.assertEqual(data["models"]["unknown"], {"$.data[]": 1})
        self.assertEqual(data["chat"]["unknown"], {"$.choices[].message": 1})
        self.assertEqual((data["models"]["invalid"], data["chat"]["invalid"]), (1, 3))
        self.assertNotIn("reader-synthetic-", json.dumps(data))
        self.assertNotIn("০a".encode(), dump(data))

    def test_account_for_every_synthetic_return(self):
        records = self.report["cases"]
        self.assertEqual(len(records), 35)
        rejected, totals = Counter(), Counter()
        for case, record in records.items():
            if record["stage"] == "native_rejected":
                self.assertEqual(record.keys(), {"stage"})
            elif case == "rebuilt_too_large":
                self.assertEqual(record.keys(), {"stage", "native_usage"})
                self.assertEqual(record["native_usage"]["total_tokens"], 37)
            else:
                self.assertEqual(record["native_usage"], record["receipt_usage"])
                totals.update(record["receipt_usage"])
                if record["stage"] == "content_rejected":
                    rejected.update(record["receipt_usage"])
        self.assertEqual(records["zero_counts"]["receipt_usage"]["total_tokens"], 0)
        self.assertEqual(rejected, dict(prompt_tokens=306, completion_tokens=117, total_tokens=423))
        self.assertEqual(totals, dict(prompt_tokens=364, completion_tokens=133, total_tokens=497))
        self.assertEqual(totals, self.report["receipt_totals"])


if __name__ == "__main__":
    unittest.main()
