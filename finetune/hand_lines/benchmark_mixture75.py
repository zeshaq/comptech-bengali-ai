"""Synthetic CPU timing only. No supplied paths, emissions, labels or models."""
from hashlib import sha256
import json
import os
from statistics import median
import sys
from time import perf_counter

import numpy as np

if __package__:
    from . import mixture75 as candidate
else:
    import mixture75 as candidate

control = candidate.control
SHAPES = ((32, 128), (18, 128), (32, 192), (10, 192), (32, 256), (2, 256))
ARMS = ("old1", "new1", "old4", "new4")
ORDERS = tuple(tuple(ARMS[(i+j) % 4] for j in (0, 1, 3, 2)) for i in range(4)) * 2


def inputs():
    random = np.random.default_rng(7505)
    batches = []
    for count, frames in SHAPES:
        batch = random.standard_normal((count, 3, frames, control.K), dtype=np.float32)
        batch += 3 * random.standard_normal((count, 1, frames, control.K), dtype=np.float32)
        batch[:, :, ::2, 0] += 14
        batch.setflags(write=False)
        batches.append(batch)
    return batches


def original(batch, threads):
    """The original public mixer is serial. Adapt its validated worker for four."""
    if threads == 1:
        return control.mixture(batch)
    control.validate(batch)
    groups = candidate._shards(len(batch), threads, lambda i, j: control._mixture(batch[i:j]))
    return np.concatenate(groups)


def fingerprint(values):
    h = sha256()
    for value in values:
        if isinstance(value, np.ndarray):
            control.check(value.flags.c_contiguous, "Noncontiguous result")
            h.update(value)
        else:
            h.update(json.dumps(value, separators=(",", ":")).encode())
    return h.hexdigest()


def phase(run):
    expected = fingerprint(run("old1"))
    times = {arm: [] for arm in ARMS}
    for arm in ARMS:
        control.check(fingerprint(run(arm)) == expected, "Warm-up mismatch")
    for order in ORDERS:
        for arm in order:
            start = perf_counter()
            result = run(arm)
            times[arm].append(perf_counter() - start)
            control.check(fingerprint(result) == expected, "Timed mismatch")
            del result
    paired = {}
    for n in ("1", "4"):
        pairs = [a/b for a, b in zip(times["old"+n], times["new"+n], strict=True)]
        paired[n] = dict(median=median(pairs), low=min(pairs), high=max(pairs),
                         faster=sum(v > 1 for v in pairs))
    return dict(output=expected, raw_seconds=times, paired=paired,
                median_ms={k: 1000*median(v) for k, v in times.items()})


def benchmark():
    batches = inputs()
    source = fingerprint(batches)

    def mix(arm):
        fn = original if arm.startswith("old") else candidate.mixture
        return [fn(x, int(arm[-1])) for x in batches]

    mixtures = phase(mix)
    # One synthetic, zero-valued suffix table. No fitting or label sequences.
    root = control.ref.CharacterLM.__new__(control.ref.CharacterLM)
    root.classes = control.K
    root._table = {b"": np.zeros(control.K - 1, dtype=np.float64)}
    prior = control.Prior(root)
    with control.compiled() as (lib, build):
        def decode(arm):
            fn = control.decode if arm.startswith("old") else candidate.decode
            return [fn(lib, x, prior, int(arm[-1])) for x in batches]
        winners = phase(decode)
    control.check(fingerprint(batches) == source and prior.fingerprint() == prior.hash, "Input mutation")
    return dict(kind="synthetic", python=sys.version.split()[0], numpy=np.__version__,
                cpus=sorted(os.sched_getaffinity(0)), shapes=SHAPES, orders=ORDERS,
                input_sha256=source, prior_sha256=prior.hash, library=build["binary"],
                mixtures=mixtures, winners=winners)


if __name__ == "__main__":
    print(json.dumps(benchmark(), sort_keys=True, allow_nan=False))
