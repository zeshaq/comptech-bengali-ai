"""Synthetic CPU timings only. Run equal input triples through all twelve decoders in each arm."""
import argparse
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np

if __package__:
    from . import portable_beam as native
else:
    import portable_beam as native

SEED = 121756
BLOCKS = "8fe9bfdbd3a6c8a9bba74637353c8be46994dd043626e6c5401ae5fa788f5ffa"
PRIOR = "90eced81c2e3f38f340262563f7b1f06475680cb34f513b14ddee1f4d8fef28b"
PATHS = "18d394ab5a97572b1a02f5623f5e05d7e36f2d69025c971ba221bffe98fe666d"
ARMS = ("python", "cpp1", "cpp4")
PLAN = tuple(permutations(ARMS))
check = native.check


def inputs():
    """Invent three unrelated width buckets with blank spans and ambiguous emissions."""
    rng = np.random.default_rng(SEED)
    fitting = [rng.integers(1, 45, 48, dtype=np.uint8).tobytes() for _ in range(256)]
    batches = []
    for steps in (128, 192, 256):
        shape = (8, 3, steps, native.K)
        logits = rng.standard_normal(shape, dtype=np.float32)
        for i, triple in enumerate(logits):
            sequence = rng.integers(1, native.K, steps//4)
            sequence[2::7] = sequence[1:-1:7]
            for j, trace in enumerate(triple):
                trace[:, 0] += 6
                for k, c in enumerate(sequence):
                    pos = 4*k + int(rng.integers(0, 3))
                    trace[pos:pos+2, c] += 6+(i+j)%5
        logits.setflags(write=False)
        batches.append(logits)
    return fitting, batches


def fingerprint(batches):
    h = sha256()
    for batch in batches:
        native.validate(batch)
        h.update(repr((batch.dtype.str, batch.shape)).encode())
        h.update(memoryview(batch).cast("B"))
    return h.hexdigest()


def pinned_output(rows):
    return sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run(lib, blocks, lm, prior, expected, expected_lm, expected_paths):
    """Benchmark all preparation from a checked, packed block through all raw path ID lists."""
    check(blocks and fingerprint(blocks) == expected, "Changed inputs")
    check(prior.fingerprint() == prior.hash == expected_lm, "Changed language model terms")
    lines = sum(len(x) for x in blocks)
    def one(arm, batch):
        if arm == "python":
            native.validate(batch)
            return [native.ref.decode(x, lm) for x in batch]
        return native.decode(lib, batch, prior, {"cpp1": 1, "cpp4": 4}[arm])

    gold = one("python", blocks[0][:1])
    for arm in ARMS[1:]:
        check(one(arm, blocks[0][:1]) == gold, "Wrong warm-up paths")
    raw = {a: [] for a in ARMS}
    for order in PLAN:
        for arm in order:
            start = perf_counter()
            results = [r for x in blocks for r in one(arm, x)]
            elapsed = perf_counter()-start
            check(len(results) == lines and all(len(x) == 12 for x in results), "Missing output")
            check(pinned_output(results) == expected_paths, "Decoded paths changed")
            raw[arm].append(elapsed)
    check(fingerprint(blocks) == expected, "Modified benchmark inputs")
    check(prior.fingerprint() == expected_lm, "Modified language model terms")
    return dict(n=lines, plan=PLAN, inputs_sha256=expected, paths_sha256=expected_paths, seconds=raw,
                lines_per_second={k: lines/median(s) for k, s in raw.items()},
                paired_ratio={k: [baseline/elapsed for baseline, elapsed in zip(raw["python"], raw[k], strict=True)]
                              for k in ARMS[1:]})


def synthetic():
    fitting, batches = inputs()
    start = perf_counter()
    lm = native.ref.CharacterLM(fitting)
    fit = perf_counter()-start
    start = perf_counter()
    table = native.Prior(lm)
    prepare = perf_counter()-start
    start = perf_counter()
    with native.compiled() as (lib, build):
        build_seconds = perf_counter()-start
        report = run(lib, batches, lm, table, BLOCKS, PRIOR, PATHS)
    return dict(kind="synthetic", seed=SEED, numpy=np.__version__, python=sys.version.split()[0],
                cpus=len(os.sched_getaffinity(0)),
                threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
                wrapper=native.digest(native.__file__), harness=native.digest(__file__), build=build,
                fit_seconds=fit, build_seconds=build_seconds, pack_seconds=prepare,
                lm_sha256=table.hash, lm_lines=lm.lines, lm_tokens=lm.tokens, **report)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("out", type=Path)
    out = p.parse_args().out
    check(not out.exists() and not out.is_symlink() and out.parent.is_dir()
          and not any((d/".git").exists() for d in out.resolve().parents), "Fresh output outside Git only")
    result = synthetic()
    with out.open("x", encoding="ascii") as f:
        print(json.dumps(result, sort_keys=True, allow_nan=False), file=f)
    print(native.digest(out), result["lines_per_second"])
