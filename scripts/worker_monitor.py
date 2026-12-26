"""Refresh a user-private HTML page from a single local overnight queue."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

if __package__:
    from . import lab_dashboard as dashboard
    from .worker_budget import ISSUES
else:
    import lab_dashboard as dashboard
    from worker_budget import ISSUES

TITLES = ("GPU queue review", "Inventory dashboard", "Result comparison",
          "Worker benchmark", "Workflow validation", "Coordination pilot plan",
          "Document mapping review", "Recovery review", "Local handoff")
DONE = {"saved", "local summary", "committed", "already committed"}
PHASES = {"done":"Complete", "incomplete":"Incomplete", "stopped":"Stopped",
          "expired":"Expired", "quota":"Quota pause", "ready":"Ready",
          "cooldown":"Cooldown", "running":"Running", "retry":"Retry pending",
          "blocked":"Blocked"}


def snapshot(root, service):
    def read(name):
        return json.loads((root/name).read_text(), object_pairs_hook=dashboard.unique_fields)
    plan = read("queue-state.json")
    state = read("CURRENT-STATE.json")
    jobs = state["jobs"]
    if state["schema"] != 1 or tuple(j["issue"] for j in jobs) != ISSUES:
        raise ValueError("Wrong plan")
    phase = plan["status"]
    status = PHASES[phase]
    live = service["ActiveState"] == "active"
    if service["ActiveState"] == "failed":
        status = "Failed"
    elif not live and phase in ("running","cooldown","ready","retry"):
        status = "Interrupted"
    running = plan.get("running") if phase == "running" and live else None
    if running is not None and (type(running) is not int or running not in range(5,9)):
        raise ValueError("Unknown slot")
    rows = []
    tokens = retries = 0
    for i, job in enumerate(jobs):
        total = job["tokens"]
        if total is not None:
            dashboard.check_counts([total])
            tokens += total
        attempts = len(job["attempts"])
        retries += max(0, attempts-1)
        if i == running:
            label = "Running"
        elif job["status"] in DONE:
            label = "Complete"
        elif i in plan["skipped"] or job["status"] == "blocked":
            label = "Blocked"
        elif job["status"] in ("failure","coding failure"):
            label = "Failed"
        elif job["status"] in ("pending", "tests", "start", "start coding"):
            label = "Waiting"
        else:
            raise ValueError("Unrecognized job state")
        rows.append((label, attempts, total))
    counts = [label for label, _, _ in rows]
    completed = counts.count("Complete")
    if phase == "done" and completed != len(jobs):
        raise ValueError("Inconsistent completion")
    recorded = state["known_tokens"]
    dashboard.check_counts([recorded])
    if tokens > recorded:
        raise ValueError("Invalid usage")
    memory = service.get("MemoryCurrent", "")
    return dict(status=status, rows=rows, known=recorded, retries=retries,
                memory=round(int(memory)/1048576) if live and memory.isdecimal() else None,
                active=counts.count("Running"), waiting=counts.count("Waiting"),
                failed=counts.count("Failed")+counts.count("Blocked"), completed=completed)


def section(data, timestamp):
    if data is None:
        return f'<section><h2>Worker queue · Unavailable</h2><p>Check the local service and receipts. Last check {timestamp}</p></section>'
    rows = []
    for i,(status, attempts, tokens) in enumerate(data["rows"]):
        total = "Unknown" if tokens is None else f"{tokens:,}"
        rows.append(f'<tr><th scope="row">{TITLES[i]}</th><td>{status}</td><td>{attempts}</td><td>{total}</td></tr>')
    mem = "Unknown" if data["memory"] is None else str(data["memory"]) + " MiB"
    return f"""<section><h2>Worker queue &nbsp; <mark>{data['status']}</mark></h2>
    <p>{data['completed']} of 9 complete · {data['active']} running · {data['waiting']} waiting ·
    {data['failed']} blocked or failed · {data['retries']} CLI retries</p>
    <p>Recorded CLI tokens <b>{data['known']:,}</b> · Service memory {mem} · GPU reservations unknown</p>
    <details><summary>View the nine jobs</summary><div class="scroll"><table>
    <thead><tr><th>Task</th><th>State</th><th>Recorded CLI attempts</th><th>Tokens</th></tr></thead>
    <tbody>{"".join(rows)}</tbody></table></div></details>
    <small>Last check {timestamp} · Local queue only · Refreshes every minute.
    Treat readings over two minutes old as stale. Usage updates when each job finishes.</small></section>"""


def refresh(root, output, service):
    now = datetime.now().astimezone()
    try:
        data = snapshot(root,service)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        data = None
    monitor = section(data, now.strftime("%d %b %Y, %H:%M:%S %z"))
    page = dashboard.research(dashboard.reviewed_snapshot(), now.date())
    page = page.replace("<head>", '<head><meta http-equiv="refresh" content="60">')
    page = page.replace("</header>", "</header>"+monitor, 1)
    page = page.replace("Offline snapshot", "Research snapshot · Local queue monitor")
    if output.suffix != ".html" or output.is_symlink():
        raise ValueError("Expected a local HTML file")
    with TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp)/"index.html"
        path.write_text(page, encoding="utf-8")
        path.chmod(0o600)
        path.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("unit")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        status = subprocess.check_output(["systemctl", "--user", "show",
              "-p", "ActiveState,MemoryCurrent,LoadState", "--", args.unit], text=True, timeout=4)
        fields = dict(line.split("=",1) for line in status.splitlines())
        if fields.get("LoadState") != "loaded":
            fields = {}
    except (OSError, subprocess.SubprocessError, ValueError):
        fields = {}
    refresh(args.root, args.output, fields)
