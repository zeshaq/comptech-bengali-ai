"""Compact context, admission decisions and private Codex usage receipts."""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile


MODEL = "gpt-6.2-sol"
EFFORT = "low"
# Slot order in the local Bengali AI Lab plan, including the initial drill.
ISSUES = ("33", "34", "35", "32", "36", "47", "30", "31", "handoff")
DEPENDENCIES = {
    "34": {"31"}, "35": {"34", "29"}, "32": {"31"}, "36": {"34", "32", "33"}, "47": {"31"},
    "30": {"28"}, "31": set(),
}
TARGETS = {"34": 12000, "35": 12000, "32": 12000, "36": 12000,
           "30": 4000, "31": 4000, "handoff": 0}


def gate(issue, completed):
    if issue in completed:
        return "complete"
    if issue == "handoff":
        return "local"
    if issue not in DEPENDENCIES or not DEPENDENCIES[issue] <= completed:
        return "blocked"
    return "ready"


def section(document, heading):
    for block in re.split(r"^## ", document, flags=re.M)[1:]:
        title, _, content = block.partition("\n")
        if title == heading:
            return content.strip()
    raise ValueError("Missing task section")


def functions(source, names):
    blocks = {}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef) and node.name in names:
            blocks[node.name] = ast.get_source_segment(source, node)
    if blocks.keys() != names:
        raise ValueError("Missing task function")
    return "\n\n".join(blocks.values())


def read_usage(log):
    records = []
    legacy, *marked = log.split("=== worker attempt ===\n")
    for attempt in re.split(r"^OpenAI Codex v", legacy, flags=re.M)[1:] + marked:
        header = attempt.partition("session id:")[0][:1500]
        fields = dict(re.findall(r"^(model|reasoning effort): ([^\n]+)", header, re.M))
        totals = re.findall(r"^tokens used\s*\n([0-9,]+)$", attempt, re.M)
        model = fields.get("model")
        effort = fields.get("reasoning effort")
        records.append(dict(model=model, effort=effort,
                            matches_policy=model == MODEL and effort == EFFORT,
                            tokens=int(totals[-1].replace(",", "")) if totals else None))
    return records


def snapshot(folder):
    events = {}
    journal = folder / "progress.jsonl"
    if journal.exists():
        for line in journal.read_text().splitlines():
            row = json.loads(line)
            events[row["slot"]] = row
    jobs = []
    known_tokens = 0
    for slot, issue in enumerate(ISSUES):
        attempts = []
        for kind in ("coding", "session"):
            log = folder / f"{slot+1:02d}-{kind}.log"
            if log.exists():
                attempts.extend(read_usage(log.read_text(errors="replace")))
        known = sum(a["tokens"] or 0 for a in attempts)
        known_tokens += known
        event = events.get(slot, {})
        status = event.get("event", "pending")
        total = known if attempts and all(a["tokens"] is not None for a in attempts) else None
        if status in {"blocked", "local summary"} and not attempts:
            total = 0
        target = TARGETS.get(issue, 3000)
        jobs.append(dict(issue=issue, status=status, head=event.get("head", "")[:8],
                         tokens=total, target=target, attempts=attempts,
                         over_target=total > target if total is not None else None))
    return dict(schema=1, jobs=jobs, known_tokens=known_tokens)


def save(folder, name, text):
    with NamedTemporaryFile(mode="w", dir=folder, delete=False) as output:
        output.write(text)
    Path(output.name).replace(folder / name)


def refresh(folder):
    state = snapshot(folder)
    lines = ["# Bengali Lab overnight usage", "",
             f"Recorded CLI tokens across attempts: {state['known_tokens']:,}. "
             "Missing totals remain unknown. Targets block new retries. A single call may exceed its target.", "",
             "| Issue | Last event | Commit | Model / effort | Tokens | Target |",
             "| --- | --- | --- | --- | ---: | ---: |"]
    for job in state["jobs"]:
        attempts = job["attempts"]
        models = ", ".join(f"{a['model']} / {a['effort']}" for a in attempts) or "—"
        total = job["tokens"]
        value = "—" if total is None else f"{total:,}"
        if job["over_target"]:
            value = "**" + value + "**"
        lines.append(f"| {job['issue']} | {job['status']} | {job['head']} | "
                     f"{models} | {value} | {job['target']:,} |")
    save(folder, "CURRENT-STATE.json", json.dumps(state, indent=2) + "\n")
    save(folder, "usage.md", "\n".join(lines) + "\n")
    return state


class BudgetStop(RuntimeError):
    """A further model request needs manual review."""


def check_retry(log):
    """The controller holds the writer lock. Enforce limits before a new call."""
    match = re.fullmatch(r"(\d{2})-(coding|session)\.log", log.name)
    if not match:
        return
    slot = int(match[1]) - 1
    if not 0 <= slot < len(ISSUES) - 1:
        raise BudgetStop("Not a model slot")
    attempts = []
    for kind in ("coding", "session"):
        path = log.with_name(f"{slot+1:02d}-{kind}.log")
        if path.exists():
            rows = read_usage(path.read_text(errors="replace"))
            if not rows or any(a["tokens"] is None or not a["matches_policy"] for a in rows):
                raise BudgetStop("Unverified prior usage")
            attempts.extend(rows)
    target = TARGETS.get(ISSUES[slot], 3000)
    if len(attempts) >= 2 or sum(a["tokens"] for a in attempts) >= target:
        raise BudgetStop("Slot retry or token limit reached")


def invoke(cli, repo, prompt, log, result, mode, timeout, observer=None):
    """Pin the routine profile even in clones without trusted project settings."""
    def notify(state, tokens=None):
        if observer is not None:
            try:
                observer((state, tokens))
            except (OSError, ValueError, TypeError, AttributeError, RecursionError):
                # A missing diagnostic must never cause a second model request.
                pass

    cache = result.with_name(result.name + ".verified")
    def signature():
        key = [str(repo), MODEL, EFFORT, mode, prompt]
        request = hashlib.sha256(json.dumps(key).encode()).hexdigest()
        return request + " " + hashlib.sha256(result.read_bytes()).hexdigest()

    if result.is_file() and cache.is_file() and cache.read_text() == signature():
        notify("cached")
        return
    check_retry(log)
    cache.unlink(missing_ok=True)
    result.unlink(missing_ok=True)
    cmd = [cli, "exec", "--model", MODEL, "--effort", EFFORT, "--no-subagents",
           "--ephemeral", "--sandbox", mode, "--web-search", "disabled", "-o", str(result), "-"]
    offset = log.stat().st_size if log.exists() else 0
    notify("started")
    try:
        with log.open("ab") as stream:
            stream.write(b"\n=== worker attempt ===\n")
            stream.flush()
            subprocess.run(cmd, input=prompt.encode(), cwd=repo, stdout=stream,
                           stderr=stream, check=True, timeout=timeout)
        with log.open("rb") as stream:
            stream.seek(offset)
            attempts = read_usage(stream.read().decode(errors="replace"))
        if len(attempts) != 1 or not attempts[0]["matches_policy"]:
            raise ValueError("Check the routine model and effort before accepting output")
        if not result.is_file() or not result.read_text().strip():
            raise ValueError("Missing worker result")
        save(cache.parent, cache.name, signature())
    except BaseException:
        notify("failed")
        raise
    notify("completed", attempts[0]["tokens"])


def review_context(root, issue):
    """Read only the committed sections needed by the three review jobs."""
    def read(path):
        return subprocess.check_output(["git", "show", "HEAD:" + path], cwd=root, text=True)

    if issue == "47":
        return section(read("docs/AI-LAB.md"), "Optional Paperclip pilot")
    if issue == "30":
        return "\n".join([
            section(read("docs/DOCUMENT-FACTORY.md"), "DATA-03 financial annotation audit"),
            functions(read("scripts/findoc_mapping.py"), {"audit", "valid_box"}),
            read("scripts/test_findoc_mapping.py"),
        ])
    if issue == "31":
        source = read("scripts/test_lab_job.py")
        names = re.findall(r"def (test_\w+)\(", source)
        return "\n".join([
            functions(read("scripts/lab_job.py"), {"run", "show", "claim_devices"}),
            "All existing tests: " + ", ".join(names),
            functions(source, {"test_retry_prelaunch_once", "test_interrupted_after_launch_cannot_retry",
                               "test_stale_lock_marker", "test_failed_plan_cannot_become_live_retry"}),
        ])
    raise ValueError("Unknown review issue")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Existing private job directory")
    args = parser.parse_args()
    target = args.folder.resolve(strict=True)
    if not (target / "progress.jsonl").is_file() or any(
            (p / ".git").exists() for p in (target, *target.parents)):
        parser.error("Expected a private job journal outside Git")
    print(refresh(target)["known_tokens"])
