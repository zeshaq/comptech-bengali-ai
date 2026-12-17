"""Exact CPU mixture candidate for the study 68 decoder. No file or model I/O.

mixture(batch, threads=1) returns the contiguous FP64 log mixture.
decode(lib, batch, prior, threads) runs the unchanged bounded search on it.
Pass immutable-for-the-call FP32 triples in the original seed order. The
bitwise comparison uses NumPy 2.5.5 with default round-to-nearest arithmetic.
"""
from concurrent.futures import ThreadPoolExecutor
import math

import numpy as np

if __package__:
    from . import ensemble_search as control
else:
    import ensemble_search as control


def _fill(batch, output):
    """One validated shard. Keep each class reduction contiguous and complete."""
    frames, classes = batch.shape[-2:]
    # The two main FP64 buffers together use at most 1.46 MiB per worker.
    step = frames if frames <= 192 else frames // 2
    values = np.empty((3, step, classes), dtype=np.float64)
    scratch = np.empty_like(values)
    normalizer = np.empty((3, step, 1), dtype=np.float64)
    first, second, third = values
    high, low = scratch[:2]
    offset = math.log(3)
    for row, dest in zip(batch, output, strict=True):
        for start in range(0, frames, step):
            block = slice(start, start + step)
            np.copyto(values, row[:, block])
            np.max(values, axis=2, keepdims=True, out=normalizer)
            values -= normalizer
            np.exp(values, out=scratch)
            np.sum(scratch, axis=2, keepdims=True, out=normalizer)
            np.log(normalizer, out=normalizer)
            values -= normalizer

            # Keep the left fold ((first + second) + third) in log space.
            # Put the larger operand first *within* each symmetric pair to
            # make the scalar logaddexp branch predictable. Reuse exp storage.
            for other in (second, third):
                np.maximum(first, other, out=high)
                np.minimum(first, other, out=low)
                np.logaddexp(high, low, out=first)
            np.subtract(first, offset, out=dest[block])


def _shards(rows, threads, run):
    """Return contiguous shard results in source order. The caller owns shard 0."""
    workers = min(rows, threads)
    if workers == 1:
        return [run(0, rows)]

    def shard(i):
        return run(rows*i//workers, rows*(i+1)//workers)

    with ThreadPoolExecutor(max_workers=workers-1) as pool:
        jobs = [pool.submit(shard, i) for i in range(1, workers)]
        return [shard(0), *(job.result() for job in jobs)]


def mixture(batch, threads=1):
    """Finite contiguous aligned FP32 (1..32, 3, T, 165) to FP64 (N, T, 165)."""
    control.check(type(threads) is int and threads in (1, 4), "Invalid mixture thread count")
    control.validate(batch)
    logp = np.empty((len(batch), *batch.shape[2:]), dtype=np.float64)

    def mix(first, last):
        _fill(batch[first:last], logp[first:last])

    _shards(len(batch), threads, mix)
    return logp


def decode(lib, batch, prior, threads):
    """Same inputs, shard boundaries, search and raw winning ID lists as study 68."""
    control.plan(prior, threads)
    control.validate(batch)

    def decode_shard(first, last):
        logp = np.empty((last-first, *batch.shape[2:]), dtype=np.float64)
        _fill(batch[first:last], logp)
        ids, sizes, _ = control.search(lib, logp, prior, 1, ranks=1)
        return [ids[i, 0, :sizes[i, 0]].tolist() for i in range(len(logp))]

    return [row for group in _shards(len(batch), threads, decode_shard) for row in group]
