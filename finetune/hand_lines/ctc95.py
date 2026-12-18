"""Study 95. Exact fixed-candidate CTC scores without a language term.

with compiled() as (lib, build):
    scores = likelihood(lib, logp, paths, 4)

For each of four streams (three readers and the frame mixture) the output
columns follow the raw collapsed paths in the supplied order. Channel 0 is
blank. All frames including margins enter the forward sum.
"""
from contextlib import contextmanager
import ctypes as ct
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from . import portable_beam as old
else:
    import portable_beam as old

check = old.check
SOURCE = Path(__file__).resolve().with_suffix(".cpp")
PORTABLE = "354b6e1ec78cf05555c431d49e0c6d1121bb006f360fcdc32668f711ab85fa86"
NATIVE = "3bd29a9fa9f339b360d7b54446a8ec29218f65e0f1486f775c7d12fe33b28f4c"
LIBRARY = "7780d4849cfafcbc40d832281c764cdc3d94e8a16df9dd841ffb5522c3de3831"


@contextmanager
def compiled():
    """Compile only the checked source in a private directory and verify before loading."""
    check(old.digest(old.__file__) == PORTABLE and old.digest(old.ref.__file__) == old.REFERENCE
          and not SOURCE.is_symlink() and old.digest(SOURCE) == NATIVE, "Unexpected CTC source")
    check(all(old.digest(p) == h for p, h in old.TOOLCHAIN.items()), "Unexpected compiler")
    with TemporaryDirectory(prefix="ctc95-", dir="/tmp") as tmp:
        base = Path(tmp)
        source, binary = base/"ctc95.cpp", base/"ctc95.so"
        source.write_bytes(SOURCE.read_bytes())
        check(old.digest(source) == NATIVE, "Changed build source")
        subprocess.run([next(iter(old.TOOLCHAIN)), *old.FLAGS, source.name, "-o", binary.name],
                       check=True, cwd=base, env={"PATH": "/usr/bin:/bin", "LC_ALL": "C", "TMPDIR": tmp})
        check(binary.is_file() and not binary.is_symlink() and old.digest(binary) == LIBRARY,
              "Unexpected library bytes")
        lib = ct.CDLL(str(binary))
        p, n = ct.c_void_p, ct.c_size_t
        lib.ctc95.argtypes = [p, n, n, p, n, n, p, n, n]
        lib.ctc95.restype = ct.c_int
        yield lib, dict(wrapper=old.digest(__file__), source=NATIVE, portable=PORTABLE,
                        reference=old.REFERENCE, binary=LIBRARY, toolchain=old.TOOLCHAIN, flags=old.FLAGS)


def likelihood(lib, logp, paths, threads):
    """Return finite (4, len(paths)) FP64 natural log probabilities.

    Supply normalized contiguous FP64 (4, T, 165) rows, 1–256 frames,
    and 1–64 distinct feasible lists of nonblank IDs. The empty target
    is valid. Use one or four CPU threads.
    """
    check(type(threads) is int and threads in (1, 4), "Invalid thread count")
    check(old.valid_array(logp, np.float64, 3) and logp.shape[0] == 4 and 1 <= logp.shape[1] <= 256
          and logp.shape[2] == 165, "Invalid frame layout")
    check(type(paths) is list and 1 <= len(paths) <= 64, "Invalid path count")
    steps, count = logp.shape[1], len(paths)
    ids = np.zeros((count, steps), dtype=np.uint8)
    for i, path in enumerate(paths):
        check(type(path) is list and len(path) <= steps and all(type(c) is int and 1 <= c <= 164 for c in path),
              "Expected a list of nonblank IDs")
        ids[i, :len(path)] = path
    scores = np.empty((4, count), dtype=np.float64)
    status = lib.ctc95(logp.ctypes.data, logp.size, steps, ids.ctypes.data, ids.size, count,
                       scores.ctypes.data, scores.size, threads)
    check(status == 0, f"Invalid CTC rows, duplicate or infeasible targets, or native failure ({status})")
    check(np.isfinite(scores).all(), "Nonfinite CTC result")
    return scores
