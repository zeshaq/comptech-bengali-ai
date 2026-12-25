from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import worker_budget as budget


class WorkerBudget(unittest.TestCase):
    def test_retries_counted_and_missing_usage_unknown(self):
        log = ("OpenAI Codex v1\nmodel: gpt-6.2-sol\nreasoning effort: low\n"
               "session id: abc\ntokens used\n1,200\n")
        records = budget.read_usage(log + log + "OpenAI Codex v1\nmodel: other\n")
        self.assertEqual([entry["tokens"] for entry in records], [1200, 1200, None])
        self.assertTrue(records[0]["matches_policy"])
        self.assertFalse(records[2]["matches_policy"])

    def test_sections_and_code(self):
        self.assertEqual(budget.section("## Live\nhello\n## Archive\nold", "Live"), "hello")
        with self.assertRaises(ValueError):
            budget.section("## Old\nhello", "Live")
        code = "def a():\n    pass\n\ndef b():\n    return 5"
        self.assertEqual(budget.functions(code, {"b"}), "def b():\n    return 5")

    def test_gate(self):
        self.assertEqual(budget.gate("36", {"34", "32", "33"}), "ready")
        self.assertEqual(budget.gate("36", {"34", "33"}), "blocked")
        self.assertEqual(budget.gate("36", {"36"}), "complete")
        self.assertEqual(budget.gate("handoff", set()), "local")
        self.assertEqual(budget.gate("unknown", set()), "blocked")

    def test_summary_uses_evidence(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "01-session.log").write_text(
                "OpenAI Codex v1\nmodel: gpt-6.2-sol\nreasoning effort: low\n"
                "session id: abc\ntokens used\n3,001\n")
            (folder / "progress.jsonl").write_text(
                '{"event":"saved","slot":0,"issue":"#33"}\n'
                '{"event":"coding failure","slot":1,"reason":"private failure"}\n')
            state = budget.snapshot(folder)
            self.assertEqual(state["known_tokens"], 3001)
            self.assertTrue(state["jobs"][0]["over_target"])
            self.assertEqual(state["jobs"][1]["status"], "coding failure")
            self.assertNotIn("private failure", str(state))
            self.assertIsNone(state["jobs"][1]["tokens"])
            self.assertEqual(budget.snapshot(folder), state)

    def test_review_packets(self):
        root = Path(__file__).resolve().parents[1]
        for issue in ("47", "30", "31"):
            packet = budget.review_context(root, issue)
            self.assertLess(len(packet), 11000)
            self.assertNotIn("Previous checkpoint", packet)
        self.assertIn("denominator", budget.review_context(root, "47"))
        self.assertIn("test_retry_prelaunch_once", budget.review_context(root, "31"))

    def test_model_check_and_stale_output(self):
        from unittest.mock import patch

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            result = folder / "answer"
            log = folder / "log"
            result.write_text("old result")

            def fake(cmd, **kwargs):
                self.assertFalse(result.exists())
                self.assertEqual(cmd[cmd.index("--model") + 1], budget.MODEL)
                self.assertEqual(cmd[cmd.index("--effort") + 1], "low")
                kwargs["stdout"].write(b"OpenAI Codex v1\nmodel: other\nreasoning effort: low\n")
                result.write_text("incorrect model")

            events = []
            with patch.object(budget.subprocess, "run", side_effect=fake):
                with self.assertRaises(ValueError):
                    budget.invoke("codex", folder, "fixture", log, result, "read-only", 30, observer=events.append)
            self.assertEqual(events, [("started", None), ("failed", None)])

    def test_reuse_only_identical_requests(self):
        from unittest.mock import patch
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            result = folder / "answer"
            log = folder / "log"

            def complete(cmd, **kwargs):
                kwargs["stdout"].write(b"OpenAI Codex v1\nmodel: gpt-6.2-sol\nreasoning effort: low\n"
                                       b"session id: abc\ntokens used\n876\n")
                result.write_text("verified output")

            events = []
            with patch.object(budget.subprocess, "run", side_effect=complete) as call:
                for prompt in ("same", "same", "different"):
                    budget.invoke("codex", folder, prompt, log, result, "read-only", 30, observer=events.append)
                self.assertEqual(events, [("started", None), ("completed", 876), ("cached", None),
                                          ("started", None), ("completed", 876)])
                self.assertEqual(call.call_count, 2)
                result.write_text("changed")
                budget.invoke("codex", folder, "different", log, result, "read-only", 30)
                self.assertEqual(call.call_count, 3)

                def unavailable(event):
                    raise OSError("metrics unavailable")

                budget.invoke("codex", folder, "different", log, result, "read-only", 30,
                              observer=unavailable)
                self.assertEqual(call.call_count, 3)
            records = budget.read_usage("=== worker attempt ===\ninterrupted\n" + log.read_text())
            self.assertEqual([r["tokens"] for r in records], [None, 876, 876, 876])

    def test_numbered_job_retry_ceiling(self):
        from unittest.mock import patch
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            log = folder / "05-coding.log"
            result = folder / "answer"
            result.write_text("keep")
            header = "=== worker attempt ===\nmodel: gpt-6.2-sol\nreasoning effort: low\n"
            for body in (header, header + "tokens used\n12,000\n",
                         (header + "tokens used\n10\n") * 2):
                log.write_text(body)
                with patch.object(budget.subprocess, "run") as call:
                    with self.assertRaises(budget.BudgetStop):
                        budget.invoke("codex", folder, "new", log, result, "read-only", 30)
                    call.assert_not_called()
                self.assertEqual(result.read_text(), "keep")
            log.write_text(header + "tokens used\n11,999\n")
            budget.check_retry(log)
            log.write_text(header + "tokens used\n12,000\n")
            budget.check_retry(folder / "06-session.log")
