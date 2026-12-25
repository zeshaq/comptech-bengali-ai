"""Local Codex diagnostics. Never persist an event payload or grant permission."""
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

EVENTS = ("SessionStart", "PreToolUse", "PostToolUse", "PostModelRequest",
          "SubagentStop", "PreCompact", "SessionEnd")
MODELS = {"gpt-6.2-sol", "gpt-6.3-astra", "gpt-6-luna"}
WORKER_STATES = ("started", "completed", "failed", "cached")
ROOT = Path(__file__).resolve().parents[1]


def folder():
    path = subprocess.check_output(
        ["git", "rev-parse", "--absolute-git-dir"], cwd=ROOT, timeout=1,
        stderr=subprocess.DEVNULL, text=True).strip()
    return Path(path) / "bengali-metrics"


def bucket(event):
    model = event.get("model")
    model = model if model in MODELS else "other"
    role = "worker" if event.get("agent_id") else "session"
    return model + "/" + role


def account(totals, event):
    state = event.get("status")
    totals[state if state in ("completed", "failed", "cancelled") else "unknown"] += 1
    totals["attempts"] += 1
    usage = event.get("token_usage")
    usage = usage if type(usage) is dict else {}
    missing = False
    for key in ("input_tokens", "output_tokens"):
        value = usage.get(key)
        if type(value) is int and value >= 0:
            totals[key] += value
            totals["observed_tokens"] += value
        else:
            missing = True
    if missing:
        totals["missing_usage"] += 1
    cached, inputs = usage.get("cached_input_tokens"), usage.get("input_tokens")
    if type(cached) is int and type(inputs) is int and 0 <= cached <= inputs:
        totals["cached_input_tokens"] += cached
    else:
        totals["missing_cache"] += 1


def update(report, event):
    name = event["hook_event_name"]
    if name == "WorkerAttempt":
        counts = report.setdefault("supervisor", {})
        state = event["status"]
        counts[state] = counts.get(state, 0) + 1
        value = event.get("cli_tokens")
        if type(value) is int and value >= 0:
            counts["cli_tokens"] = counts.get("cli_tokens", 0) + value
        elif state in ("completed", "failed"):
            counts["missing_usage"] = counts.get("missing_usage", 0) + 1
        return
    events = report.setdefault("events", {})
    events[name] = events.get(name, 0) + 1
    if name == "PostModelRequest":
        groups = report.setdefault("usage", {})
        key = bucket(event)
        counts = Counter(groups.get(key, {}))
        account(counts, event)
        groups[key] = dict(counts)
    if name == "PostToolUse":
        response = event.get("tool_response")
        code = response.get("exit_code") if isinstance(response, dict) else None
        outcome = "unknown" if type(code) is not int else ("zero" if code == 0 else "nonzero")
        outcomes = report.setdefault("tool_exits", {})
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
    if name == "PreCompact":
        report["before_compaction"] = dict(events)


def save(directory, event):
    key = hashlib.sha256(event["session_id"].encode()).hexdigest()
    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.is_symlink() or directory.stat().st_mode & 0o077:
        raise ValueError("unsafe metrics directory")
    target = directory / (key + ".json")
    with (directory / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report = json.loads(target.read_text()) if target.exists() else {}
        update(report, event)
        with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as tmp:
            json.dump(report, tmp, sort_keys=True)
        os.replace(tmp.name, target)


def worker(directory, job, state, cli_tokens=None):
    """Record only supervisor observations, separate from native model events."""
    if state not in WORKER_STATES:
        raise ValueError("Unexpected worker state")
    save(directory, dict(hook_event_name="WorkerAttempt", session_id="scheduler/" + job,
                         status=state, cli_tokens=cli_tokens))


def observer(directory, job):
    def record(observation):
        state, tokens = observation
        worker(directory, job, state, tokens)
    return record


def context(event):
    name = event["hook_event_name"]
    if name == "SessionStart":
        return "Bengali AI Lab. Start with the current handoff section and assigned issue. Keep held-out inputs sealed."
    if name == "PreToolUse":
        command = (event.get("tool_input") or {}).get("command", "")
        if isinstance(command, str) and re.search(
                r'\b(?:git\s+(?:push|commit)|docker\s+pull|pip3?\s+install|npm\s+install|lab_job\.py\s+(?:ocr|train-lines|train-print))\b', command):
            return "Check the project approval and GPU reservation requirements for this operation."
    return None


def summary(directory):
    counts = Counter()
    supervisor = Counter()
    groups = {}
    sessions = 0
    for path in directory.glob("*.json"):
        if path.is_symlink() or not re.fullmatch("[0-9a-f]{64}.json", path.name):
            continue
        record = json.loads(path.read_text())
        if "supervisor" in record:
            data = record["supervisor"]
            for key in (*WORKER_STATES, "cli_tokens", "missing_usage"):
                if type(data.get(key)) is int and data[key] >= 0:
                    supervisor[key] += data[key]
            continue
        sessions += 1
        for label, group in record.get("usage", {}).items():
            model, _, role = label.partition("/")
            if model not in MODELS | {"other"} or role not in {"worker", "session"}:
                continue
            safe = {key: group[key] for key in (
                "input_tokens", "output_tokens", "cached_input_tokens", "attempts",
                "missing_usage", "missing_cache", "failed", "cancelled", "observed_tokens")
                if type(group.get(key)) is int and group[key] >= 0}
            groups.setdefault(label, Counter()).update(safe)
            counts.update(safe)
    return dict(supervisor=dict(supervisor), sessions=sessions, attempts=counts["attempts"], by_model_role=groups,
                missing_cache=counts["missing_cache"],
                missing_usage=counts["missing_usage"], failed=counts["failed"],
                cancelled=counts["cancelled"], observed_tokens=counts["observed_tokens"],
                cached_subset=counts["cached_input_tokens"],
                coverage="observed local hook events only")


def main():
    if sys.argv[1:2] == ["summary"]:
        directory = Path(sys.argv[2]) if len(sys.argv) == 3 else folder()
        print(json.dumps(summary(directory), indent=2))
        return
    try:
        event = json.load(sys.stdin)
        if event.get("hook_event_name") not in EVENTS or not event.get("session_id"):
            return
        save(folder(), event)
        hint = context(event)
        reply = {}
        if hint:
            reply["hookSpecificOutput"] = dict(hookEventName=event["hook_event_name"],
                                               additionalContext=hint)
        print(json.dumps(reply))
    except (OSError, ValueError, AttributeError, TypeError, RecursionError, subprocess.SubprocessError):
        # Diagnostics never decide whether an action is allowed.
        print("{}")


if __name__ == "__main__":
    main()
