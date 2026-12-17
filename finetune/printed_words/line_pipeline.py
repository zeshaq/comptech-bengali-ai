"""Bounded one-batch CPU lookahead for the unchanged printed-line observer."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import re
import resource
import sys
from time import monotonic_ns

import ink
from ink import require

MODES = ("serial", "prefetch", "contexts")
INK = "bcea3c1b5c6acabea6e82aeeaed614d453a53ada20fe34fd128f6eebb30ce172"
FIELDS = {"words", "gaps", "extent", "contrast"}
SECOND = 10**9


def _encode(row):
    """Exactly the sorted JSONL representation used by observe_confidence."""
    return (json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n").encode("utf-8")


def _blind(items):
    records = []
    for item in items:
        require(type(item) is dict and item.keys() == ink.KEYS
                and type(item["id"]) is str and re.fullmatch("[0-9a-f]{64}", item["id"])
                and item["id"] == item["image_sha256"] and item["img"] == item["id"] + ".png"
                and type(item["width"]) is type(item["height"]) is int
                and 4 <= item["width"] <= 2048 and 4 <= item["height"] <= 256,
                "Require blind PNG identities only")
        records.append(item.copy())
    require(records and len({item["id"] for item in records}) == len(records),
            "Empty or repeated input identities")
    return records


class _Ready:
    """Replay the exact gap views once requested by read_scratch.predict."""

    def __init__(self, line):
        self._line = line
        self._views = tuple(line.contexts())
        require(len(self._views) == len(line.gaps), "Expected one view per gap")

    def contexts(self):
        return iter(self._views)

    def __getattr__(self, name):
        return getattr(self._line, name)


def _prepare(folder, chunk, line_factory, contexts):
    # This function has no model, device, Torch or output path.
    start = monotonic_ns()
    lines = [line_factory(ink.load_image(folder, item)) for item in chunk]
    if contexts:
        lines = [_Ready(line) for line in lines]
    return lines, monotonic_ns() - start


def _peak_kib():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (peak + 1023) // 1024 if sys.platform == "darwin" else peak


def collect(folder, items, model, device, *, line_factory, observe, synchronize, mode="serial", batch=32):
    """Return the original ordered rows plus a separate timing profile.

    The caller validates the manifest, pins the factory, model and observer,
    performs warm-up and synchronizes before entering. Only a pure CPU
    pixels-to-line factory may run on the worker. Pass observe_confidence.observe
    and torch.cuda.synchronize unchanged for the lab comparison.
    """
    require(mode in MODES and type(batch) is int and 1 <= batch <= 128, "Bad pipeline or batch")
    require(ink.digest(Path(ink.__file__)) == INK, "Unexpected line reader")
    items = _blind(items)
    order = sha256(_encode(dict(batch=batch, items=items))).hexdigest()
    workers = int(mode != "serial")
    rows, intervals = [], []
    prepare = wait = observed = 0
    initial = _peak_kib()
    start = previous = monotonic_ns()
    with (ThreadPoolExecutor(max_workers=1, thread_name_prefix="printed-line") if workers
          else nullcontext()) as pool:
        pending = None
        if pool:
            pending = pool.submit(_prepare, folder, items[:batch], line_factory, mode == "contexts")
        try:
            for offset in range(0, len(items), batch):
                chunk = items[offset:offset+batch]
                if pool:
                    lines, duration = pending.result()
                    pending = None
                else:
                    lines, duration = _prepare(folder, chunk, line_factory, False)
                ready = monotonic_ns()
                prepare += duration
                wait += ready - previous
                if not offset:
                    fill = ready - start
                following = offset + batch
                if pool and following < len(items):
                    pending = pool.submit(_prepare, folder, items[following:following+batch],
                                          line_factory, mode == "contexts")
                before = monotonic_ns()
                outputs = observe(model, lines, device)
                for item, record in zip(chunk, outputs, strict=True):
                    require(type(record) is dict and record.keys() == FIELDS, "Unexpected observer fields")
                    rows.append(dict(item, **record))
                synchronize()
                del lines, outputs
                done = monotonic_ns()
                observed += done - before
                intervals.append(done - previous)
                previous = done
        finally:
            if pending is not None:
                pending.cancel()
    # Pool shutdown joins any running work, including on exceptions.
    finish = monotonic_ns()
    intervals[-1] += finish - previous
    elapsed = (finish - start) / SECOND
    return rows, dict(mode=mode, workers=workers, lookahead_batches=workers, batch=batch, n=len(items),
                      script_sha256=ink.digest(Path(__file__)), ink_sha256=INK, order_sha256=order,
                      batch_seconds=[ns / SECOND for ns in intervals], seconds=elapsed, lines_s=len(items)/elapsed,
                      prepare_seconds=prepare / SECOND, wait_seconds=wait / SECOND, observe_seconds=observed / SECOND,
                      fill_seconds=fill / SECOND, drain_seconds=(finish - previous) / SECOND,
                      initial_peak_process_rss_kib=initial, peak_process_rss_kib=_peak_kib())


def verify(serial_path, candidate_path, items):
    """Require identical canonical observation bytes and recompute both collector hashes.

    Use independently bound private runs of the same model, line factory,
    manifest, order, batch and stack. This only checks the stored outputs.
    """
    paths = [Path(serial_path), Path(candidate_path)]
    require(all(p.is_file() and not p.is_symlink() for p in paths) and not paths[0].samefile(paths[1]),
            "Supply two separate regular observation files")
    items = _blind(items)
    observations, predictions = sha256(), sha256()
    regions = gaps = 0
    with paths[0].open("rb") as serial, paths[1].open("rb") as candidate:
        for item, left, right in zip(items, serial, candidate, strict=True):
            require(left == right, "Observation bytes differ")
            row = json.loads(left)
            require(type(row) is dict and row.keys() == ink.KEYS | FIELDS and left == _encode(row)
                    and all(type(row[k]) is type(v) and row[k] == v for k, v in item.items())
                    and type(row["words"]) is type(row["gaps"]) is list, "Changed format or input order")
            observations.update(left)
            predictions.update(_encode(dict(item, words=row["words"])))
            regions += len(row["words"])
            gaps += len(row["gaps"])
    return dict(n=len(items), regions=regions, gaps=gaps, observations_sha256=observations.hexdigest(),
                predictions_sha256=predictions.hexdigest())
