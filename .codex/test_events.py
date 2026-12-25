"""Run with python3 -B -m unittest discover -s .codex."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import events


class Activity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "metrics"
        self.event = dict(session_id="private-id", model="gpt-6.2-sol",
                          hook_event_name="PostModelRequest", status="completed",
                          token_usage=dict(input_tokens=10, output_tokens=3,
                                           cached_input_tokens=7, reasoning_output_tokens=1))

    def test_both_cli_profiles(self):
        for home in (".codex", ".codex-2"):
            with patch.dict("os.environ", CODEX_HOME=str(Path.home() / home)):
                events.save(self.folder, self.event)
                events.worker(self.folder, "job", "started")
        result = events.summary(self.folder)
        self.assertEqual(result["observed_tokens"], 26)
        self.assertEqual(result["supervisor"], {"started": 2})
        self.assertEqual({k: v["observed_tokens"] for k, v in result["by_account"].items()},
                         {"codex": 13, "codex2": 13})
        self.assertEqual(len(list(self.folder.glob("*.json"))), 3)

    def test_concurrent_workers_and_retries(self):
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda _: events.save(self.folder, self.event), range(20)))
        for status in ("failed", "cancelled"):
            events.save(self.folder, dict(self.event, status=status, token_usage=None))
        counts = events.summary(self.folder)
        self.assertEqual(counts["attempts"], 22)
        self.assertEqual(counts["failed"], 1)
        self.assertEqual(counts["cancelled"], 1)
        self.assertEqual(counts["observed_tokens"], 260)
        self.assertEqual(counts["cached_subset"], 140)
        self.assertEqual(counts["missing_usage"], 2)

    def test_bad_counters_are_unknown(self):
        for value in (True, -1, 11, None, "7"):
            usage = dict(self.event["token_usage"], cached_input_tokens=value)
            events.save(self.folder, dict(self.event, token_usage=usage))
        counts = events.summary(self.folder)
        self.assertEqual(counts["missing_cache"], 5)
        self.assertEqual(counts["missing_usage"], 0)
        self.assertEqual(counts["observed_tokens"], 65)

    def test_partial_usage_preserves_available_counts(self):
        for usage in (dict(input_tokens=14, output_tokens=2), dict(output_tokens=4)):
            events.save(self.folder, dict(self.event, token_usage=usage))
        counts = events.summary(self.folder)
        self.assertEqual(counts["missing_usage"], 1)
        self.assertEqual(counts["missing_cache"], 2)
        self.assertEqual(counts["observed_tokens"], 20)
        self.assertEqual(counts["by_model_role"]["gpt-6.2-sol/session"]["input_tokens"], 14)

    def test_no_payloads_or_raw_identifiers(self):
        for name in events.EVENTS:
            record = dict(self.event, hook_event_name=name, agent_id="private-worker",
                          agent_type="private-role", model="private-model",
                          transcript_path="private-path", error="private-error",
                          tool_response={"exit_code": 1, "text": "private-result"},
                          tool_input={"command": "git push private-target"})
            output = io.StringIO()
            with patch.object(events, "folder", return_value=self.folder), \
                    patch("sys.stdin", io.StringIO(json.dumps(record))), \
                    patch("sys.stdout", output), patch("sys.argv", ["events.py"]):
                events.main()
            self.assertNotIn("private-", output.getvalue())
            self.assertNotIn("permissionDecision", output.getvalue())
            json.loads(output.getvalue())
        for path in self.folder.iterdir():
            self.assertNotIn("private-", path.name + path.read_text())
        report = json.loads(next(self.folder.glob("*.json")).read_text())
        self.assertEqual(report["tool_exits"], {"nonzero": 1})
        self.assertEqual(set(report["events"]), set(events.EVENTS))

    def test_registration(self):
        config = json.loads(Path(events.__file__).with_name("hooks.json").read_text())
        self.assertEqual(set(config["hooks"]), set(events.EVENTS))
        for name, groups in config["hooks"].items():
            self.assertEqual(len(groups), 1)
            if name in ("PreToolUse", "PostToolUse"):
                self.assertEqual(groups[0]["matcher"], "^Bash$")
            self.assertIn("/.codex/events.py", groups[0]["hooks"][0]["command"])

    def test_reminders(self):
        self.assertIn("Bengali", events.context(dict(hook_event_name="SessionStart")))
        for command in ("git push", "docker pull image", "python3 scripts/lab_job.py ocr"):
            self.assertTrue(events.context(dict(hook_event_name="PreToolUse",
                                                tool_input=dict(command=command))))
        self.assertIsNone(events.context(dict(hook_event_name="PreToolUse",
                                              tool_input=dict(command="git status -sb"))))

    def test_worker_and_native_counters_stay_separate(self):
        events.save(self.folder, self.event)
        events.worker(self.folder, "private-job", "started")
        events.worker(self.folder, "private-job", "completed", 13)
        result = events.summary(self.folder)
        self.assertEqual(result["sessions"], 1)
        self.assertEqual(result["observed_tokens"], 13)
        self.assertEqual(result["supervisor"], {"started": 1, "completed": 1, "cli_tokens": 13})
        self.assertNotIn("private-job", str(result))
        for path in self.folder.iterdir():
            self.assertNotIn("private-job", path.name + path.read_text())

    def test_unsafe_metrics_directory(self):
        self.folder.mkdir(mode=0o755)
        self.folder.chmod(0o755)
        with self.assertRaises(ValueError):
            events.save(self.folder, self.event)
