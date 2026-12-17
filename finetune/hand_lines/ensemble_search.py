"""One raw ensemble beam_lm path per line. CPU only, no model or file inputs.

with compiled() as (lib, build):
    prior = Prior(lm)  # immutable suffix weights and upper bounds
    paths = decode(lib, batch, prior, 4)
batch has shape (1..32, 3, T, 165), T in {128,192,256,320,384}.
Outputs are ordered collapsed nonblank ID lists before logical interpretation.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes as ct
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from . import portable_beam as old
else:
    import portable_beam as old

ref = old.ref
check = ref.check
K, WIDTH, LIMIT, BLOCK = 165, 16, 32, 16
FRAMES = (128, 192, 256, 320, 384)
PORTABLE = "354b6e1ec78cf05555c431d49e0c6d1121bb006f360fcdc32668f711ab85fa86"
SOURCE = Path(__file__).resolve().with_suffix(".cpp")
NATIVE = "b471e34668a078739d7b7f55cd5589d9ddcdd8be278b9c7b37a5aa535c7259be"
LIBRARY = "33730b552821746250e3421611f8d9b01d3bce9db3f5a7f9332578789cd51ae2"


@contextmanager
def compiled():
    """Load only our digest-checked temporary build with the pinned portable flags."""
    check(old.digest(old.__file__) == PORTABLE and old.digest(ref.__file__) == old.REFERENCE
          and not SOURCE.is_symlink() and old.digest(SOURCE) == NATIVE, "Unexpected decoder source")
    check(all(old.digest(p) == h for p, h in old.TOOLCHAIN.items()), "Unexpected compiler")
    with TemporaryDirectory(prefix="prefix68-", dir="/tmp") as tmp:
        base = Path(tmp)
        source, binary = base/"ensemble.cpp", base/"ensemble.so"
        source.write_bytes(SOURCE.read_bytes())
        check(old.digest(source) == NATIVE, "Changed build source")
        subprocess.run([next(iter(old.TOOLCHAIN)), *old.FLAGS, source.name, "-o", binary.name],
                       check=True, cwd=base, env={"PATH": "/usr/bin:/bin", "LC_ALL": "C", "TMPDIR": tmp})
        check(binary.is_file() and not binary.is_symlink() and old.digest(binary) == LIBRARY,
              "Unexpected library bytes")
        lib = ct.CDLL(str(binary))
        p, n = ct.c_void_p, ct.c_size_t
        lib.ensemble16.argtypes = [p, n, n, n] + [p, n]*7 + [n, n]
        lib.ensemble16.restype = ct.c_int
        yield lib, dict(wrapper=old.digest(__file__), source=NATIVE, portable=PORTABLE,
                        reference=old.REFERENCE, binary=LIBRARY, toolchain=old.TOOLCHAIN, flags=old.FLAGS)


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Prior:
    """One-time validation of the exact portable table. Expose read-only bytes only."""
    _keys: memoryview
    _terms: memoryview
    _maxima: bytes
    hash: str
    bounds_sha256: str

    def __init__(self, lm):
        table = old.Prior(lm)
        terms = table.terms
        check(terms.min() >= -1e40 and terms.max() <= 1e40, "Invalid prior magnitude")
        maxima = np.maximum.reduceat(terms, range(0, K-1, BLOCK), axis=1)
        raw = np.column_stack((maxima, maxima.max(axis=1))).tobytes()
        object.__setattr__(self, "_keys", memoryview(table.keys).cast("B"))
        object.__setattr__(self, "_terms", memoryview(table.terms).cast("B"))
        object.__setattr__(self, "_maxima", raw)
        object.__setattr__(self, "hash", table.hash)
        object.__setattr__(self, "bounds_sha256", sha256(raw).hexdigest())

    def fingerprint(self):
        h = sha256(self._keys)
        h.update(self._terms)
        return h.hexdigest()

    @property
    def keys(self):
        return np.frombuffer(self._keys, np.uint32)

    @property
    def terms(self):
        return np.frombuffer(self._terms, np.float64).reshape(-1, K-1)

    @property
    def maxima(self):
        return np.frombuffer(self._maxima, np.float64).reshape(-1, 1+(K-2+BLOCK)//BLOCK)


def plan(prior, threads):
    check(type(prior) is Prior and type(threads) is int and threads in (1, 4), "Invalid decode plan")


def search(lib, logp, prior, threads, *, counters=None, full_scan=False, ranks=WIDTH):
    """Return 1 or 16 ranks (IDs, lengths, scores). Unfilled ranks have score -inf.

    Optional dict counters count nonblank positions in the extension pass, mandatory
    live-child merges and positions bypassed by each strict bound. Merges occur
    first and may overlap bypassed positions.
    """
    plan(prior, threads)
    check(type(full_scan) is bool and type(ranks) is int and ranks in (1, WIDTH), "Invalid search mode")
    check(old.valid_array(logp, np.float64, 3) and 1 <= len(logp) <= LIMIT
          and 1 <= logp.shape[1] <= max(FRAMES) and logp.shape[2] == K, "Invalid log weight batch")
    rows, steps = logp.shape[:2]
    ids = np.zeros((rows, ranks, steps), dtype=np.uint8)
    sizes = np.empty((rows, ranks), dtype=np.uint16)
    scores = np.empty((rows, ranks), dtype=np.float64)
    stats = np.empty((rows, 4), dtype=np.uint64)
    args = [logp.ctypes.data, logp.size, rows, steps]
    arrays = (prior.keys, prior.terms, prior.maxima, ids, sizes, scores, stats)
    for arr in arrays:
        args.extend((arr.ctypes.data, arr.size))
    status = lib.ensemble16(*args, threads, int(not full_scan))
    check(status == 0, f"Invalid native data or thread failure ({status})")
    check(np.isfinite(scores[:, 0]).all() and (sizes <= steps).all(), "Invalid search result")
    if counters is not None:
        counters.update(zip(("positions", "merges", "row_bypass", "block_bypass"),
                            stats.sum(axis=0).tolist(), strict=True))
    return ids, sizes, scores


def validate(batch):
    check(old.valid_array(batch, np.float32, 4) and 1 <= len(batch) <= LIMIT and batch.shape[1] == 3
          and batch.shape[2] in FRAMES and batch.shape[3] == K and np.isfinite(batch).all(),
          "Expected one to 32 finite contiguous FP32 triples from one bucket")


def mixture(batch):
    """Use the original float64 log-softmax and probability mixture in seed order."""
    validate(batch)
    return _mixture(batch)


def _mixture(batch):
    logp = np.empty((len(batch), *batch.shape[2:]), dtype=np.float64)
    for i, row in enumerate(batch):
        logp[i] = ref.combine([ref.log_probs(x) for x in row])
    return logp


def _decode(lib, batch, prior, threads, full_scan):
    plan(prior, threads)
    validate(batch)
    workers = min(threads, len(batch))

    def shard(rank):
        first = len(batch)*rank//workers
        last = len(batch)*(rank+1)//workers
        logp = _mixture(batch[first:last])
        ids, sizes, _ = search(lib, logp, prior, 1, full_scan=full_scan, ranks=1)
        return [ids[i, 0, :sizes[i, 0]].tolist() for i in range(len(logp))]

    if workers == 1:
        return shard(0)
    # Each worker runs a serial mixture and native search. The caller is worker 0.
    with ThreadPoolExecutor(max_workers=workers-1) as pool:
        jobs = [pool.submit(shard, rank) for rank in range(1, workers)]
        result = shard(0)
        for job in jobs:
            result.extend(job.result())
    return result


def decode(lib, batch, prior, threads):
    """Exactly one weighted ensemble search per row, no greedy or individual paths."""
    return _decode(lib, batch, prior, threads, False)


def decode_full_scan(lib, batch, prior, threads):
    """Matched baseline. Evaluate every nonblank extension without using upper bounds."""
    return _decode(lib, batch, prior, threads, True)


# Synthetic receipts from the independent, unchanged portable_beam control.
SYNTHETIC = "80ea9a01eadfd7427f6dc8b2d687d6cb6fbe4b7006322be0a1a80f430e0e6ba5"
MIXTURE = "200b502cb145efcf920ba12c7dd26bc06688876c0cdd1b633c6dcbb59682b718"
RANKS = "6fd6f4ab8d5e513b1f59fe7a5fee7a5e20a9f5bf220dfe0d8a6525844bf7c96a"
WINNERS = "2232a7c5c646fcc641e3c3efaf47b42ae703e576dba0b7241982b0ada2923369"
BOUNDS = "da45e83bac0379e658d5347fa1061dc6fbbc32d1a2b82235151f656d1d5806fe"
ARMS = ("scan1", "bound1", "scan4", "bound4")
PLAN = tuple(tuple(ARMS[(start+j) % 4] for j in (0, 1, 3, 2)) for start in range(4))*2


def synthetic():
    """Run all checks and the paired synthetic benchmark. No supplied paths or data."""
    from collections import Counter
    import os
    from statistics import median
    import sys
    from time import perf_counter
    if __package__:
        from . import benchmark_beam as bench
    else:
        import benchmark_beam as bench

    check(old.digest(bench.__file__) == SYNTHETIC, "Unexpected synthetic generator")
    training, blocks = bench.inputs()
    check(bench.fingerprint(blocks) == bench.BLOCKS, "Changed synthetic triples")
    t = perf_counter()
    lm = ref.CharacterLM(training)
    fit_seconds = perf_counter()-t
    t = perf_counter()
    prior = Prior(lm)
    pack_seconds = perf_counter()-t
    check(prior.fingerprint() == prior.hash == bench.PRIOR and prior.bounds_sha256 == BOUNDS,
          "Changed language model or maxima")
    t = perf_counter()
    with compiled() as (lib, build):
        build_seconds = perf_counter()-t
        stats, control, mixtures = Counter(), [], []
        ranked, mixed = sha256(), sha256()
        with old.compiled() as (original, old_build):
            baseline = old.Prior(lm)
            for block in blocks:
                control.extend(old.decode(original, block, baseline, 1))
                x = mixture(block)
                mixed.update(x.tobytes())
                mixtures.append(x)
                gold = [v[:, 1] for v in old.search(original, x, baseline, 1)]
                for matrix in gold:
                    ranked.update(matrix.tobytes())
                for full in (True, False):
                    audit = {}
                    got = search(lib, x, prior, 4, full_scan=full, counters=audit)
                    check(all(a.tobytes() == b.tobytes() for a, b in zip(gold, got, strict=True)),
                          "Changed ranked paths or scores")
                    if not full:
                        stats.update(audit)
            check(mixed.hexdigest() == MIXTURE and ranked.hexdigest() == RANKS
                  and bench.pinned_output(control) == bench.PATHS
                  and bench.pinned_output([r["beam_lm"] for r in control]) == WINNERS,
                  "Changed portable control")

        def run(key, arrays):
            threads = int(key[-1])
            if arrays is blocks:
                method = decode_full_scan if key.startswith("scan") else decode
                return [row for x in blocks for row in method(lib, x, prior, threads)]
            return [search(lib, x, prior, threads, full_scan=key.startswith("scan")) for x in mixtures]

        def validate_output(values, arrays):
            if arrays is blocks:
                check(bench.pinned_output(values) == WINNERS, "Changed raw paths")
            else:
                fingerprint = sha256()
                for group in values:
                    for value in group:
                        fingerprint.update(value.tobytes())
                check(fingerprint.hexdigest() == RANKS, "Changed ranked paths")

        timings = {}
        for phase, arrays in (("triples", blocks), ("ranks", mixtures)):
            raw = {key: [] for key in ARMS}
            for key in ARMS:
                validate_output(run(key, arrays), arrays)
            for order in PLAN:
                for key in order:
                    start = perf_counter()
                    results = run(key, arrays)
                    elapsed = perf_counter()-start
                    validate_output(results, arrays)
                    raw[key].append(elapsed)
                    del results
            timings[phase] = dict(seconds=raw,
                lines_per_second={k: len(control)/median(s) for k, s in raw.items()},
                paired_ratio={n: [a/b for a, b in zip(raw["scan"+n], raw["bound"+n], strict=True)]
                              for n in ("1", "4")})
        check(bench.fingerprint(blocks) == bench.BLOCKS and prior.fingerprint() == bench.PRIOR,
              "Modified synthetic inputs or prior")
        return dict(kind="synthetic", n=len(control), seed=bench.SEED, plan=PLAN, counts=stats, timings=timings,
                    fit_seconds=fit_seconds, pack_seconds=pack_seconds, build_seconds=build_seconds,
                    build=build, control=old_build, inputs=bench.BLOCKS, prior=bench.PRIOR, maxima=BOUNDS,
                    synthetic=SYNTHETIC, mixture=MIXTURE, ranks=RANKS, winners=WINNERS, portable_paths=bench.PATHS,
                    python=sys.version.split()[0], numpy=np.__version__, affinity=sorted(os.sched_getaffinity(0)),
                    threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})


if __name__ == "__main__":
    import argparse
    import json
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(synthetic(), sort_keys=True, allow_nan=False))
