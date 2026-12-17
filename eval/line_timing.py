"""Reproduce every winning path in each timed arm on internal line-development logits."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

if __package__:
    from . import line_decode as replay
else:
    import line_decode as replay
import benchmark_beam as timing

native = timing.native
check, digest = replay.check, replay.digest
OUTPUTS = "0efbfebda72b6eb2f52ada257f3c9a29c512289471a7a0f8fdd5961e3fd7a7ab"
SOURCES = {
    replay: "17251a3cf1bb035576eeeab8dc19c9e1ea31ded532dcf0d4f265056ceb7172bd",
    replay.pilot: "4edc96064b3868eda54b65cc5d14189bc49671412ea2b24a6eef39a64863b27a",
    replay.study: "52c9dda2ad21ce9dfbc2372663af250f53c1f9206ba4b7a46865c56980f718ae",
    native: "354b6e1ec78cf05555c431d49e0c6d1121bb006f360fcdc32668f711ab85fa86",
    timing: "80ea9a01eadfd7427f6dc8b2d687d6cb6fbe4b7006322be0a1a80f430e0e6ba5",
}
THREADS = dict.fromkeys(("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"),"1")


def pack(arrays):
    check(tuple(arrays) == (512, 768, 1024), "Changed width order")
    blocks = []
    for width, n in replay.pilot.BUCKETS.items():
        parts = arrays[width]
        check(len(parts) == 3, "Expected three logical readers")
        for x in parts:
            replay.verify_array(x, width, n)
        for i in range(0,n,32):
            batch = np.stack([x[i:i+32] for x in parts], axis=1)
            native.validate(batch)
            batch.setflags(write=False)
            blocks.append(batch)
    check(len(blocks) == 24 and [len(x) for x in blocks if len(x) < 32] == [18,10,2], "Dropped tail")
    return blocks


def expected(rows):
    keys = [(w,slot) for w,n in replay.pilot.BUCKETS.items() for slot in range(n)]
    check(len(rows) == len(keys) == 702 and all(
        (r["bucket"], r["slot"]) == k and set(r["raw"]) == set(replay.KEYS)
        for r,k in zip(rows, keys, strict=True)), "Missing or reordered original results")
    return timing.pinned_output([r["raw"] for r in rows])


def cores(allowed):
    def attr(i, name):
        return int(Path(f"/sys/devices/system/cpu/cpu{i}/topology/{name}").read_text())
    check(len(allowed) == 4 and len({attr(i, "core_id") for i in allowed}) == 4 and
          len({attr(i, "physical_package_id") for i in allowed}) == 1, "Require four separate cores, one socket")
    return sorted(allowed)


def written(record):
    return (json.dumps(record, allow_nan=False, sort_keys=True)+"\n").encode()


def prepare(lab):
    check(all(digest(Path(m.__file__)) == pin for m,pin in SOURCES.items())
          and native.ref is replay.beam and all(os.environ.get(k) == v for k,v in THREADS.items()),
          "Changed timing code or threading")
    affinity = cores(os.sched_getaffinity(0))
    arrays, reports = replay.emissions(lab)
    root = lab/"beam56/outputs"
    doc = json.loads(replay.pilot.pinned(root/"summary.json", OUTPUTS))
    check(doc["gpu"] == reports and doc["host"] == replay.HOST and doc["lock"] == replay.LOCK and
          doc["decoder"] == native.REFERENCE and doc["trainer"] == native.ref.FIT_PIN and
          doc["source"] == SOURCES[replay], "Different input procedure")
    bound = replay.pilot.pinned(root/"traces.jsonl", doc["outputs"]["traces"])
    paths = expected(list(map(json.loads,bound.splitlines())))
    begin = perf_counter()
    blocks = pack(arrays)
    packing = perf_counter()-begin
    begin = perf_counter()
    lm = native.ref.fit_lm(lab/"lines47/fit")
    fit = perf_counter()-begin
    check(lm.lines == doc["lm_lines"] == 11234 and lm.tokens == doc["lm_tokens"], "Wrong language model")
    begin = perf_counter()
    prior = native.Prior(lm)
    prepare_time = perf_counter()-begin
    proof = dict(source=digest(Path(__file__)), inputs=timing.fingerprint(blocks), paths=paths,
                 prior=prior.hash, binary=native.LIBRARY, outputs=OUTPUTS, order=timing.PLAN,
                 cores=affinity, numpy=np.__version__, python=sys.version.split()[0], threads=THREADS)
    startup = dict(input_pack_seconds=packing, fit_seconds=fit, prior_pack_seconds=prepare_time)
    return proof, startup, blocks, lm, prior


def run(lab, folder, pin):
    check(folder.is_dir() and not folder.is_symlink() and not folder.stat().st_mode & 0o077
          and not any((p/".git").exists() for p in (folder.resolve(), *folder.resolve().parents)),
          "Use private storage outside Git")
    lock = folder/"timing.lock"
    raw = None if pin is None else replay.pilot.pinned(lock,pin)
    check({p.name for p in folder.iterdir()} == (set() if raw is None else {lock.name}),
          "Expected an unused timing directory")
    proof, startup, blocks, lm, prior = prepare(lab)
    if raw is None:
        with lock.open("xb") as file:
            file.write(written(proof))
        return digest(lock)
    check(written(proof) == raw, "Changed timing inputs")
    start = datetime.now(timezone.utc).isoformat()
    begin = perf_counter()
    with native.compiled() as (lib, build):
        startup["build_seconds"] = perf_counter()-begin
        data = timing.run(lib, blocks, lm, prior, proof["inputs"], proof["prior"], proof["paths"])
    result = dict(lock=pin, start=start, ended=datetime.now(timezone.utc).isoformat(),
                  build=build, startup=startup, **data)
    out = folder/"timing.json"
    with out.open("xb") as file:
        file.write(written(result))
    return digest(out)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--pin")
    args = cli.parse_args()
    print(run(args.lab, args.folder, args.pin))
