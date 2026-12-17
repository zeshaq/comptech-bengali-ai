"""Width-16 CTC prefix search on CPU with a private build and the frozen NumPy transforms."""
from contextlib import contextmanager
import ctypes as ct
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from . import ctc_beam as ref
else:
    import ctc_beam as ref

K, WIDTH, LIMIT = 165, 16, 32
SOURCE = Path(__file__).resolve().with_suffix(".cpp")
NATIVE = "91b9633cd69bff3285adae0999268bff3b863f0de6065dcf811146f5c73065ba"
LIBRARY = "7623e4c82755cad0e30653091ca22d9e34379c9bd72a2e38e095cda15db1bdda"
REFERENCE = "424d699c057a20008ba8b4cadb8b32c51f6ca9e3089143d5353e21d5e5648a2a"
TOOLCHAIN = {
    "/usr/bin/x86_64-linux-gnu-g++-13": "ad9c7cecc1abde5f9da20189dad25b53bf0ff1c6abd7cfed5545455bbd7b1fc7",
    "/usr/libexec/gcc/x86_64-linux-gnu/13/cc1plus": "c532b1934378fc6526caa247656a2fe3d699a2a8c3c4fab7e3531a0a8d0c41a6",
    "/usr/libexec/gcc/x86_64-linux-gnu/13/collect2": "77af1c438d3cbcc5fd2d3b8341c911146cfa3398fa08e317a1162f53898dba70",
    "/usr/bin/as": "63b1b31a8ea86adbbbe209d1de827379be1b2706f32b4b0c23b738b4a531f983",
    "/usr/bin/ld": "41e1b3cc98a1248d89ed85d25eb2b89cc198e6b84827d4ca0d11c08c57a90426",
}
FLAGS = ("-std=c++17", "-O3", "-shared", "-fPIC", "-pthread", "-ffp-contract=off", "-fno-fast-math",
         "-Wall", "-Wextra", "-Werror", "-pedantic")
check = ref.check


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


@contextmanager
def compiled():
    """No binary argument, cache or lookup in the data folder. Build from the checked source only."""
    check(not SOURCE.is_symlink() and digest(SOURCE) == NATIVE and digest(ref.__file__) == REFERENCE,
          "Unexpected decoder source")
    check(all(digest(p) == h for p, h in TOOLCHAIN.items()), "Different compiler or toolchain")
    with TemporaryDirectory(prefix="prefix16-", dir="/tmp") as tmp:
        base = Path(tmp)
        source, binary = base/"search.cpp", base/"search.so"
        source.write_bytes(SOURCE.read_bytes())
        check(digest(source) == NATIVE, "Changed build source")
        subprocess.run([next(iter(TOOLCHAIN)), *FLAGS, source.name, "-o", binary.name],
                       check=True, cwd=base, env={"PATH": "/usr/bin:/bin", "LC_ALL": "C", "TMPDIR": tmp})
        check(binary.is_file() and not binary.is_symlink() and digest(binary) == LIBRARY,
              "Unexpected library bytes")
        lib = ct.CDLL(str(binary))
        p, n = ct.c_void_p, ct.c_size_t
        lib.prefix16.argtypes = [p, n, n, n, p, n, p, n, p, n, p, n, p, n, n]
        lib.prefix16.restype = ct.c_int
        yield lib, dict(source=NATIVE, reference=REFERENCE, binary=digest(binary),
                        toolchain=TOOLCHAIN, flags=FLAGS)


def valid_array(x, dtype, ndim):
    return (type(x) is np.ndarray and x.dtype == dtype and x.ndim == ndim and
            x.flags.c_contiguous and x.flags.aligned)


class Prior:
    """Freeze the exact interpolated suffix terms used by the reference before timing."""
    def __init__(self, lm):
        check(type(lm) is ref.CharacterLM and lm.classes == K and 0 < len(lm._table) <= 500000,
              "Expected a bounded 165-channel reference prior")
        entries = []
        for key, weights in lm._table.items():
            check(type(key) is bytes and len(key) <= 3 and all(1 <= c < K for c in key)
                  and valid_array(weights, np.float64, 1) and weights.shape == (K-1,)
                  and np.isfinite(weights).all(), "Invalid language model entry")
            entries.append((int.from_bytes(key, "big"), weights))
        entries.sort(key=lambda p: p[0])
        check(entries[0][0] == 0, "Missing language model root")
        # Immutable bytes prevent callers from toggling WRITEABLE back on.
        keys = np.array([k for k, _ in entries], dtype=np.uint32)
        terms = b"".join(memoryview(v).cast("B") for _, v in entries)
        self.keys = np.frombuffer(keys.tobytes(), dtype=np.uint32)
        self.terms = np.frombuffer(terms, dtype=np.float64).reshape(len(keys), K-1)
        self.hash = self.fingerprint()

    def fingerprint(self):
        h = sha256(memoryview(self.keys).cast("B"))
        h.update(memoryview(self.terms).cast("B"))
        return h.hexdigest()


def search(lib, logp, prior, threads):
    """Return two ranked lists per row, padded to 16. A negative infinite score denotes no path."""
    check(type(threads) is int and threads in (1, 4) and type(prior) is Prior, "Unexpected plan")
    check(valid_array(logp, np.float64, 3) and 1 <= logp.shape[0] <= 4*LIMIT and
          1 <= logp.shape[1] <= 256 and logp.shape[2] == K, "Invalid frame batch")
    check(valid_array(prior.keys, np.uint32, 1) and valid_array(prior.terms, np.float64, 2)
          and prior.terms.shape == (len(prior.keys), K-1)
          and not prior.keys.flags.writeable and not prior.terms.flags.writeable,
          "Unexpected prior shape or writable prior")
    rows, frames = logp.shape[:2]
    shape = (rows, 2, WIDTH)
    ids = np.zeros((*shape, frames), dtype=np.uint8)
    sizes = np.empty(shape, dtype=np.uint16)
    scores = np.empty(shape, dtype=np.float64)
    args = [logp.ctypes.data, logp.size, rows, frames]
    for x in (prior.keys, prior.terms, ids, sizes, scores):
        args.extend((x.ctypes.data, x.size))
    status = lib.prefix16(*args, threads)
    check(status == 0, f"Invalid native data or thread failure ({status})")
    check(np.isfinite(scores[:, :, 0]).all() and (sizes <= frames).all(), "Invalid native result")
    return ids, sizes, scores


def validate(batch):
    check(valid_array(batch, np.float32, 4) and 1 <= len(batch) <= LIMIT and batch.shape[1] == 3
          and batch.shape[2] in (128, 192, 256) and batch.shape[3] == K and np.isfinite(batch).all(),
          "Expected one to 32 finite contiguous FP32 triples from one bucket")


def decode(lib, batch, prior, threads):
    """Return the same twelve collapsed ID lists per line as ctc_beam.decode, before logical order."""
    validate(batch)
    logp = np.empty((len(batch)*4, *batch.shape[2:]), dtype=np.float64)
    records = []
    for i, row in enumerate(batch):
        traces = [ref.log_probs(x) for x in row]
        group = logp[4*i:4*i+4]
        group[:3] = traces
        group[3] = ref.combine(traces)
        records.append({**{f"logical-{s}": ref.greedy(x) for s, x in zip(ref.SEEDS, row, strict=True)},
                        "greedy": ref.greedy(group[3])})
    ids, lengths, _ = search(lib, logp, prior, threads)
    for i, result in enumerate(records):
        for j, suffix in enumerate((*[f"-{s}" for s in ref.SEEDS], "")):
            k = 4*i+j
            for mode, name in enumerate(("beam", "beam_lm")):
                result[name+suffix] = ids[k, mode, 0, :lengths[k, mode, 0]].tolist()
    return records
