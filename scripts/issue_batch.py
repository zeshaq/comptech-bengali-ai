"""Local dispatch for pinned, approved GitHub issues. No execution of remote text."""
import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import time
if __package__:
    from .worker_budget import save
else:
    from worker_budget import save

ACTIONS = {36:"compute", 28:"intake", 29:"audit", 40:"pairs",
           41:"scanner", 43:"errors", 45:"training_plan"}
NEEDS = {29:(28,), 40:(28,), 41:(40,), 45:(29,)}
REPO = "zeshaq/comptech-bengali-ai"


class Quota(Exception):
    pass


class Transient(Exception):
    pass


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


def github():
    try:
        result = subprocess.run(["gh","issue","list","--repo",REPO,"--limit","100",
            "--state","open","--json","number,title,body,updatedAt"], timeout=25,
            capture_output=True,text=True)
    except subprocess.TimeoutExpired as exc:
        raise Transient from exc
    if result.returncode:
        if re.search("rate limit|quota|usage limit", result.stderr, re.I):
            raise Quota
        raise Transient
    return {str(r["number"]):digest(r) for r in json.loads(result.stdout)
            if r["number"] in ACTIONS}


def run(root,plan,fetch,action,now=time.time,sleep=time.sleep):
    pins=plan["pins"]
    if (plan["schema"]!=1 or not pins or type(plan["until"]) is not int
            or not re.fullmatch("[0-9a-f]{40}",plan["revision"])
            or any(k not in map(str,ACTIONS) or not re.fullmatch("[0-9a-f]{64}",v)
                   for k,v in pins.items())):
        raise ValueError("Invalid plan")
    path=root/"state.json"
    state=json.loads(path.read_text()) if path.exists() else dict(
        plan=digest(plan),status="ready",attempts={},done={},blocked={},ready=0)
    if state["plan"]!=digest(plan):
        raise ValueError("Plan changed")
    for k,pin in state["done"].items():
        if digest(json.loads((root/f"{k}.json").read_text()))!=pin:
            raise ValueError("Receipt changed")

    def record(status,current=0):
        state.update(status=status,current=current,updated=int(now()))
        save(root,path.name,json.dumps(state,sort_keys=True))
        return state

    if state["status"] in ("done","quota","incomplete","expired"):
        return state
    for n in ACTIONS:
        k=str(n)
        if k not in pins or k in state["done"] or k in state["blocked"]:
            continue
        if any(str(i) not in state["done"] for i in NEEDS.get(n,())):
            state["blocked"][k]="prerequisite"
            record("blocked")
            continue
        while True:
            if (root/"STOP").exists():
                return record("stopped")
            if now()>=plan["until"]:
                return record("expired")
            wait=min(plan["until"],state["ready"])-now()
            if wait>0:
                sleep(wait)
                continue
            count=state["attempts"].get(k,0)
            if count>=2:
                state["blocked"][k]="retry limit"
                record("blocked")
                break
            state["attempts"][k]=count+1
            state["ready"]=now()+45
            record("running",n)
            try:
                if fetch().get(k)!=pins[k]:
                    state["blocked"][k]="closed, missing or changed"
                elif (root/"STOP").exists():
                    return record("stopped")
                elif now()>=plan["until"]:
                    return record("expired")
                else:
                    result=action(n)
                    if not isinstance(result,dict) or not result:
                        raise ValueError("Empty receipt")
                    receipt=dict(plan=state["plan"],issue=n,action=ACTIONS[n],result=result)
                    save(root,f"{n}.json",json.dumps(receipt,sort_keys=True,allow_nan=False))
                    state["done"][k]=digest(receipt)
            except Quota:
                return record("quota",n)
            except Transient:
                if not count:
                    state["ready"]=now()+45
                    record("retry",n)
                    continue
                state["blocked"][k]="transient failure"
            except Exception as exc:
                state["blocked"][k]=type(exc).__name__
            state["ready"]=now()+30
            record("cooldown")
            break
    return record("incomplete" if state["blocked"] else "done")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--propose",nargs="+",type=int,choices=ACTIONS)
    p.add_argument("--until",type=int)
    args=p.parse_args()
    root=args.root.resolve(strict=True)
    if any((a/".git").exists() for a in (root,*root.parents)) or root.stat().st_mode & 0o077:
        p.error("Use a private directory outside Git")
    os.umask(0o077)
    revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    if subprocess.check_output(["git","status","--porcelain"]):
        p.error("Use a clean pinned checkout")
    if args.propose:
        opened=github()
        print(json.dumps(dict(schema=1,until=args.until,revision=revision,
                              pins={str(n):opened[str(n)] for n in args.propose}),indent=2))
        return
    from .batch_tasks import execute
    plan=json.loads((root/"approved.json").read_text())
    if revision!=plan["revision"]:
        p.error("Review the changed checkout")
    with (root/"dispatch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=run(root,plan,github,lambda n:execute(n,root))
        lines=["# Approved lab batch", "", "State · "+state["status"], ""]
        for n,label in ACTIONS.items():
            k=str(n)
            if k not in plan["pins"]:
                continue
            outcome="verified" if k in state["done"] else state["blocked"].get(k,"pending")
            lines.append(f"- #{n} {label} · {outcome} · attempts {state['attempts'].get(k,0)}")
        lines.extend(["","No training, model calls, issue mutations or automatic publication."])
        save(root,"handoff.md","\n".join(lines)+"\n")
        print(state["status"])


if __name__=="__main__":
    main()
