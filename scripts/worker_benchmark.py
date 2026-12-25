"""Measure CPU-only synthetic work and emit one JSON benchmark receipt."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import repeat
import json
import math
from pathlib import Path
import sys
from time import perf_counter

try:
    import resource
except ImportError:
    resource = None


MIN_THROUGHPUT_GAIN = 0.05
MAX_IO_WAIT_FRACTION = 0.20


def peak_rss_bytes():
    """Return the executing process's lifetime RSS high-water mark."""
    if resource is None or sys.platform not in ("linux", "darwin"):
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def io_counters():
    """Read aggregate Linux CPU ticks, excluding duplicated guest ticks."""
    try:
        with Path("/proc/stat").open() as stat:
            label, *fields = stat.readline().split()
        if label == "cpu" and len(fields) >= 5:
            ticks = list(map(int, fields[:8]))
            return sum(ticks), ticks[4]
    except (OSError, ValueError):
        pass
    return None


def io_wait_fraction(before, after):
    if before is None or after is None:
        return None
    total = after[0] - before[0]
    waiting = after[1] - before[1]
    return waiting / total if total > 0 and 0 <= waiting <= total else None


def work(index, rounds):
    started = perf_counter()
    payload = str(index).encode("ascii")
    for _ in range(rounds):
        payload = hashlib.sha256(payload).digest()
    return payload, perf_counter() - started, peak_rss_bytes()


def p95(values):
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def measure(workers, items, rounds, start=0):
    before = io_counters()
    started = perf_counter()
    if workers == 1:
        results = [work(index, rounds) for index in range(start, start + items)]
    else:
        results = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            # Keep submissions bounded independently of the manifest size.
            batch_size = 2 * workers
            for offset in range(0, items, batch_size):
                batch = range(start + offset, start + min(offset + batch_size, items))
                results.extend(pool.map(work, batch, repeat(rounds)))
    elapsed = perf_counter() - started
    after = io_counters()
    outputs, latencies, rss = zip(*results)
    return {
        "workers": workers,
        "completed": len(outputs),
        "elapsed_seconds": elapsed,
        "items_per_second": len(outputs) / elapsed,
        "p95_seconds": p95(latencies),
        "peak_worker_rss_bytes": max((value for value in rss if value is not None),
                                     default=None),
        "io_wait_fraction": io_wait_fraction(before, after),
    }, outputs


def sweep(worker_counts, items, rounds):
    runs = []
    serial_output = None
    stop_reason = "completed"
    for workers in worker_counts:
        row, output = measure(workers, items, rounds)
        if serial_output is None:
            serial_output = output
        row["parity"] = len(output) == items and output == serial_output
        runs.append(row)

        if not row["parity"]:
            stop_reason = "parity_failure"
            break
        io_wait = row["io_wait_fraction"]
        if io_wait is not None and io_wait >= MAX_IO_WAIT_FRACTION:
            stop_reason = "contention"
            break
        if len(runs) > 1:
            gain = row["items_per_second"] / runs[-2]["items_per_second"] - 1
            if gain < 0:
                stop_reason = "contention"
                break
            if gain < MIN_THROUGHPUT_GAIN:
                stop_reason = "plateau"
                break

    return {"items": items, "rounds": rounds, "runs": runs, "stop_reason": stop_reason}


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Throughput includes pool startup and shutdown. p95 measures item "
            "execution time. RSS is the largest single worker high-water mark. "
            "I/O wait is host-wide where available. Stop at parity failure, "
            "throughput loss, I/O wait of 20% or more, or gain below 5%."
        ),
    )
    parser.add_argument("--worker-cap", type=positive_int, required=True,
                        help="hard ceiling for the requested process counts")
    parser.add_argument("--workers", type=positive_int, nargs="+", default=[1],
                        help="worker counts to try in ascending order after the serial control")
    parser.add_argument("--items", type=positive_int, default=8)
    parser.add_argument("--rounds", type=positive_int, default=100,
                        help="SHA-256 rounds per synthetic item")
    args = parser.parse_args(argv)
    if max(args.workers) > args.worker_cap:
        parser.error("--workers exceeds --worker-cap")

    report = sweep(sorted({1, *args.workers}), args.items, args.rounds)
    report["worker_cap"] = args.worker_cap
    print(json.dumps(report))
    return int(report["stop_reason"] == "parity_failure")


if __name__ == "__main__":
    raise SystemExit(main())
