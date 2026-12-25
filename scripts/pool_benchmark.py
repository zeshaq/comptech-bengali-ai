"""Run synthetic or real document CPU preparation on two time-synchronised Linux hosts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import re
from pathlib import Path
import subprocess
import time

from . import worker_benchmark as bench


def layout(count, items):
    if count == 1:
        return [(1, items, 0)]
    cut = items * 5 // 8
    return [(count * 5 // 8, cut, 0), (count * 3 // 8, items - cut, cut)]


def stop(parity, wait, speed, previous):
    if not parity:
        return "parity"
    if wait is None or wait >= bench.MAX_IO_WAIT_FRACTION or speed < previous:
        return "contention"
    if speed < previous * (1 + bench.MIN_THROUGHPUT_GAIN):
        return "plateau"


REMOTE = """
import os, time
workers, items, start, rounds, target = map(int, sys.argv[1:6])
if workers > len(os.sched_getaffinity(0)) or time.time() >= target:
    raise SystemExit('insufficient capacity or missed barrier')
os.nice(10)
time.sleep(max(0, target - time.time()))
begin = time.time()
row, results = measure(workers, items, rounds, start)
print(json.dumps(dict(row, begin=begin, end=time.time(), start=start,
                      results=[v.hex() for v in results])))
"""


DOCUMENT = """
root = Path.home() / sys.argv[6]
records = manifest(root)


def work(index, rounds):
    started = perf_counter()
    value = prepare(root, records[index])
    return value, perf_counter() - started, peak_rss_bytes()
"""


def remote(job):
    host, shard, rounds, target, folder = job
    source = Path(bench.__file__).read_text().split('if __name__ ==')[0]
    if folder:
        source += Path(__file__).with_name("document_cpu.py").read_text() + DOCUMENT
    cmd = ["ssh", "-oBatchMode=yes", "-oConnectTimeout=7", "--", host,
           "python3", "-I", "-B", "-", *map(str, (*shard, rounds, target))]
    if folder:
        cmd.append(folder)
    return json.loads(subprocess.check_output(cmd, input=source + REMOTE, text=True, timeout=240))


def run(hosts, output, items=4096, rounds=30000, folders=None):
    output.mkdir(mode=0o700)
    if folders:
        if len(folders) != 2 or any(not re.fullmatch(r"[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)*", f)
                                    or ".." in f.split("/") for f in folders):
            raise ValueError("Expected two safe home-relative folders")
        items, rounds = 2459, 0
    previous = 0
    with ThreadPoolExecutor(2) as pool:
        for count in ((1, 16, 32) if folders else (1, 16, 32, 64)):
            target = int(time.time()) + 12
            jobs = [(h, s, rounds, target, f) for h, s, f in
                    zip(hosts, layout(count, items), folders or (None, None))]
            rows = list(pool.map(remote, jobs))
            values = [v for row in rows for v in row.pop("results")]
            if count == 1:
                control = values
            elapsed = max(r["end"] for r in rows) - min(r["begin"] for r in rows)
            speed = items / elapsed
            waits = [r["io_wait_fraction"] for r in rows]
            wait = None if None in waits else max(waits)
            parity = values == control and len(values) == items
            reason = stop(parity, wait, speed, previous)
            if any(abs(r["begin"] - target) > .1 for r in rows):
                reason = "clock_skew"
            receipt = dict(workload="real118-lines" if folders else "synthetic",
                           workers=count, items=items, rounds=rounds, shards=rows,
                           items_per_second=speed, parity=parity, stop=reason)
            (output / f"{count}.json").write_text(json.dumps(receipt))
            if reason:
                if reason in ("parity", "clock_skew"):
                    raise SystemExit(reason)
                return
            previous = speed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hosts", nargs=2)
    parser.add_argument("output", type=Path)
    parser.add_argument("--document-dirs", nargs=2, help="Home-relative Real 118 input folders")
    args = parser.parse_args()
    if len(set(args.hosts)) != 2:
        parser.error("two distinct hosts required")
    run(args.hosts, args.output, folders=args.document_dirs)
