"""Anonymous, read-only compute snapshots. No raw command output reaches HTML."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import time

PROBE = """
import os,time,subprocess,shutil,json
def ticks():
    with open('/proc/stat') as f:
        v=list(map(int,f.readline().split()[1:9]))
    return sum(v),v[3]+v[4]
a,b=ticks()
time.sleep(0.5)
c,d=ticks()
with open('/proc/meminfo') as f:
    mem={line.split(':')[0]:int(line.split()[1])//1024 for line in f}
disk=shutil.disk_usage(os.path.expanduser('~'))
def smi(query):
    return subprocess.check_output(['nvidia-smi',query,'--format=csv,noheader,nounits'],
             text=True,timeout=5).splitlines()
gpu=[list(map(int,r.split(','))) for r in smi('--query-gpu=utilization.gpu,memory.used,memory.total')]
print(json.dumps(dict(cpu=round(100*(1-(d-b)/(c-a))), threads=len(os.sched_getaffinity(0)),
    ram=[mem['MemAvailable'],mem['MemTotal']],disk=[disk.free//1048576,disk.total//1048576],
    gpu=gpu, processes=len(smi('--query-compute-apps=pid')))))
"""


def validate(r):
    def count(x):
        return type(x) is int and 0 <= x < 2**48

    def pair(v):
        return (type(v) is list and len(v)==2 and all(map(count,v))
                and v[0] <= v[1] and v[1] > 0)

    if not (type(r) is dict and set(r)=={"threads","ram","disk","gpu","cpu","processes"}
            and count(r["cpu"]) and r["cpu"] <= 100 and count(r["threads"]) and r["threads"]
            and pair(r["ram"]) and pair(r["disk"]) and count(r["processes"])
            and type(r["gpu"]) is list and len(r["gpu"]) == 2
            and all(type(g) is list and len(g)==3 and count(g[0]) and g[0]<=100
                    and pair(g[1:]) for g in r["gpu"])):
        raise ValueError("Invalid telemetry")
    return r


def probe(host):
    try:
        raw = subprocess.check_output(["ssh","-oBatchMode=yes","-oConnectTimeout=6",
            "-oStrictHostKeyChecking=yes","--",host,"python3","-I","-B","-"],
            input=PROBE, text=True, stderr=subprocess.DEVNULL, timeout=18)
        return validate(json.loads(raw))
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def panel(snapshot, now):
    try:
        at, nodes = snapshot["at"], snapshot["nodes"]
        if type(at) is not int or not 0 <= now-at <= 300 or len(nodes)!=2:
            raise ValueError
        stamp = datetime.fromtimestamp(at).astimezone().strftime("%H:%M:%S %z")
    except (TypeError, ValueError, KeyError):
        return "<section><h2>Compute servers · Unavailable</h2><p>Missing or stale sample.</p></section>"
    rows = []
    for i,node in enumerate(nodes,1):
        try:
            r = validate(node)
        except ValueError:
            rows.append(f'<tr><th>Node {i}</th><td colspan="6">Unavailable</td></tr>')
            continue
        def gib(pair):
            return " / ".join(f"{n/1024:.1f}" for n in pair)
        cards = "".join(f"<td>{g[0]}% · {gib(g[1:])}</td>" for g in r["gpu"])
        rows.append(f"""<tr><th>Node {i}</th><td>{r['cpu']}% · {r['threads']} threads</td>
        <td>{gib(r['ram'])}</td><td>{gib(r['disk'])}</td>{cards}<td>{r['processes']}</td></tr>""")
    return f"""<section><h2>Compute servers</h2><div class="scroll" tabindex="0">
    <table><thead><tr><th>Host</th><th>CPU</th><th>Available RAM</th><th>Free disk</th>
    <th>GPU 0</th><th>GPU 1</th><th>GPU processes</th></tr></thead>
    <tbody>{''.join(rows)}</tbody></table></div>
    <small>Sampled {stamp} · Memory and home disk in GiB · GPU load and used / total VRAM.
    Idle readings do not confirm reservations.</small></section>"""


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path)
    p.add_argument("hosts",nargs=2)
    p.add_argument("--until",type=int,required=True)
    p.add_argument("--repeat",action="store_true")
    args=p.parse_args()
    while time.time()<args.until:
        os.umask(0o077)
        with ThreadPoolExecutor(2) as pool:
            nodes=list(pool.map(probe,args.hosts))
        temp=args.file.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(at=int(time.time()),nodes=nodes)))
        temp.replace(args.file)
        if not args.repeat:
            break
        time.sleep(min(120,max(0,args.until-time.time())))
