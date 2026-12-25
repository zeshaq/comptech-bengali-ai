"""Run the synthetic CPU control on two time-synchronised Linux hosts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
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
workers, items, start, rounds, target = map(int, sys.argv[1:])
if workers > len(os.sched_getaffinity(0)) or time.time() >= target:
    raise SystemExit('insufficient capacity or missed barrier')
os.nice(10)
time.sleep(max(0, target - time.time()))
begin = time.time()
row, results = measure(workers, items, rounds, start)
print(json.dumps(dict(row, begin=begin, end=time.time(), start=start,
                      results=[v.hex() for v in results])))
"""


def remote(job):
    host, shard, rounds, target = job
    source = Path(bench.__file__).read_text().split('if __name__ ==')[0]
    cmd = ["ssh", "-oBatchMode=yes", "-oConnectTimeout=7", "--", host,
           "python3", "-I", "-B", "-", *map(str, (*shard, rounds, target))]
    return json.loads(subprocess.check_output(cmd, input=source + REMOTE, text=True, timeout=240))


def run(hosts, output, items=4096, rounds=30000):
    output.mkdir(mode=0o700)
    previous = 0
    with ThreadPoolExecutor(2) as pool:
        for count in (1, 16, 32, 64):
            target = int(time.time()) + 12
            jobs = [(h, s, rounds, target) for h, s in zip(hosts, layout(count, items))]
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
            receipt = dict(workers=count, items=items, rounds=rounds, shards=rows,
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
    args = parser.parse_args()
    if len(set(args.hosts)) != 2:
        parser.error("two distinct hosts required")
    run(args.hosts, args.output)
