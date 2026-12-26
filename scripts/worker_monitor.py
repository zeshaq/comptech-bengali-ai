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


def batch_panel(root):
    if __package__:
        from .issue_batch import digest
    else:
        from issue_batch import digest
    def read(key):
        return json.loads((root/f"{key}.json").read_text(),object_pairs_hook=dashboard.unique_fields)
    names={"36":"Compute checks","28":"Intake","29":"Source audit","40":"Pair inventory",
           "41":"Scanner checks","43":"Error analysis","45":"Training plan"}
    plan=read("approved")
    state=read("state")
    keys=set(plan["pins"])
    if (not keys or not keys <= names.keys() or state["plan"]!=digest(plan)
            or not set(state["done"]) <= keys or not set(state["blocked"]) <= keys):
        raise ValueError("Invalid issue plan")
    results={}
    for k,pin in state["done"].items():
        receipt=read(k)
        if digest(receipt)!=pin or receipt["plan"]!=state["plan"] or receipt["issue"]!=int(k):
            raise ValueError("Receipt mismatch")
        results[k]=receipt["result"]
    status=PHASES[state["status"]]
    if status=="Complete" and keys!=results.keys():
        raise ValueError("Incomplete receipts")
    retries=sum(max(0,v-1) for v in state["attempts"].values())
    pills=[]
    for k,title in names.items():
        if k in keys:
            color="warn" if k not in results else ""
            label=("done" if k in results else "blocked" if k in state["blocked"] else
                   status.lower() if str(state["current"])==k else "waiting")
            pills.append(f'<mark class="{color}">#{k} {title} · {label}</mark>')
    html=f"""<section><h2>GitHub issue batch · {status}</h2>
    <p>{len(results)} of {len(keys)} offline tasks complete · {len(state['blocked'])} blocked · {retries} retries</p>
    <div style="display:flex;flex-wrap:wrap;gap:8px">{''.join(pills)}</div>
    <small>Preparation tasks only. Completion does not close GitHub issues or authorize training.</small></section>"""
    if "28" in results:
        r=results["28"]
        dashboard.check_counts([r[k] for k in ("files","unique","copies","training")])
        if r["files"]!=r["unique"]+r["copies"]:
            raise ValueError("Invalid source counts")
        html+=f"""<section><h2>Document intake</h2><p>{r['files']:,} PDFs · {r['unique']:,} distinct ·
        {r['copies']} extra copies · {r['training']} cleared for training in this inventory</p></section>"""
    if "43" in results:
        rows=[]
        for key,label in (("muse","Muse"),("syllable-27","syllable-27")):
            r=results["43"][key]
            dashboard.check_counts(r.values())
            if (r["chars"],r["words"],r["numbers"])!=(103501,20206,298):
                raise ValueError("Incompatible panel")
            cells=[]
            for a,b in (("chars","chars_matched"),("words","words_read"),
                        ("numbers","numbers_read"),("conjuncts","missed_conjuncts")):
                if r[b]>r[a]:
                    raise ValueError("Invalid counts")
                missed=r[b] if a=="conjuncts" else r[a]-r[b]
                cells.append(f'<td>{missed:,} / {r[a]:,}</td>')
            for group in ("fewer","same","more"):
                cells.append(f'<td>{r.get(group+"_miss",0):,} / {r.get(group+"_words",0):,}</td>')
            rows.append(f'<tr><th>{label}</th>{"".join(cells)}</tr>')
        html+=f"""<section><h2>Missed reference content · 91 development pages</h2>
        <div class="scroll" tabindex="0"><table><thead><tr><th>Reader</th><th>Characters</th>
        <th>Words</th><th>Numbers</th><th>Conjuncts</th><th>Fewer bands</th>
        <th>Equal bands</th><th>More bands</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
        <small>Misses / reference count. Last three columns group words by crop bands versus transcript lines.
        This layout proxy cannot establish the cause of errors.</small></section>"""
    return html


def refresh(root, output, service, batch=None):
    now = datetime.now().astimezone()
    try:
        data = snapshot(root,service)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        data = None
    monitor = section(data, now.strftime("%d %b %Y, %H:%M:%S %z"))
    page = dashboard.research(dashboard.reviewed_snapshot(), now.date())
    if batch is not None:
        if __package__:
            from . import fleet
        else:
            import fleet
        try:
            report=batch_panel(batch)
        except (OSError,ValueError,KeyError,TypeError,AttributeError,RecursionError):
            report="<section><h2>Issue batch · Unavailable</h2></section>"
        try:
            sample=json.loads((batch/"fleet.json").read_text())
        except (ValueError,OSError):
            sample={}
        monitor=report+fleet.panel(sample,now.timestamp())+monitor.replace("Worker queue","Overnight queue")
        page=page.replace("Hybrid OCR results","Operations &amp; OCR").replace("Selector 01 &nbsp; ·","Lab monitor &nbsp; ·")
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
    parser.add_argument("--batch",type=Path)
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
    refresh(args.root, args.output, fields, args.batch)
