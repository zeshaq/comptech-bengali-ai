"""Drain the approved review tail of the nine-slot overnight plan once."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

if __package__:
    from . import worker_budget as budget
else:
    import worker_budget as budget

SLOTS = (5, 6, 7, 8)
QUOTA = re.compile(r"(?:usage limit|quota exceeded|insufficient_quota|usage_limit_reached|"
                   r"rate limit exceeded|too many requests|status 429|out of credits)", re.I)


def exhausted(log):
    if not log.is_file():
        return False
    last = log.read_text(errors="replace").rsplit("=== worker attempt ===", 1)[-1]
    return any(QUOTA.search(line) for line in last.splitlines() if "error" in line.lower())


def drain(root, deadline, launch, now=time.time, sleep=time.sleep):
    state = root / "queue-state.json"
    plan = json.loads(state.read_text()) if state.exists() else dict(
        attempts={}, skipped=[], ready_at=0, status="ready")

    def save(status):
        plan["status"] = status
        budget.save(root, state.name, json.dumps(plan, sort_keys=True))
        return status

    if plan["status"] in ("quota", "done", "incomplete", "expired"):
        return plan["status"]
    for slot in SLOTS:
        key = str(slot)
        report = root / f"{slot+1:02d}-report.md"
        log = root / f"{slot+1:02d}-session.log"
        while slot not in plan["skipped"]:
            if (root / "STOP").exists():
                return save("stopped")
            if now() >= deadline:
                return save("expired")
            if report.is_file() and report.stat().st_size:
                # A restart can occur after the worker publishes but before the supervisor saves.
                if plan.get("running") == slot:
                    plan.pop("running")
                    plan["ready_at"] = now() + 30
                    save("cooldown")
                break
            if exhausted(log):
                return save("quota")
            count = plan["attempts"].get(key, 0)
            if count >= 2:
                plan["skipped"].append(slot)
                save("blocked")
                break
            wait = min(deadline, plan["ready_at"]) - now()
            if wait > 0:
                sleep(wait)
                continue
            plan.update(running=slot, ready_at=now()+45)
            plan["attempts"][key] = count + 1
            save("running")
            code = launch(slot)
            plan.pop("running")
            complete = report.is_file() and report.stat().st_size > 0
            if not complete and exhausted(log):
                return save("quota")
            retry = not complete and code != 0 and count == 0
            if retry and slot != 8:
                try:
                    budget.check_retry(log)
                except budget.BudgetStop:
                    retry = False
            if not complete and not retry:
                plan["skipped"].append(slot)
            plan["ready_at"] = now() + (45 if retry else 30)
            save("retry" if retry else "cooldown")
    return save("incomplete" if plan["skipped"] else "done")


def worker(root, slot, deadline):
    proc = subprocess.Popen([sys.executable, "-B", str(root/"session.py"), str(slot)],
                            start_new_session=True)
    try:
        return proc.wait(timeout=min(550, max(1, deadline - time.time())))
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        return 124


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deadline", type=int)
    args = parser.parse_args()
    os.umask(0o077)
    root = Path(__file__).resolve().parent
    if not (root/"session.py").is_file() or not (root/"progress.jsonl").is_file():
        parser.error("Use the reviewed copy alongside the private supervisor")
    with (root/"queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = drain(root, args.deadline, lambda slot: worker(root, slot, args.deadline))
        print("Queue", result, flush=True)


if __name__ == "__main__":
    main()
