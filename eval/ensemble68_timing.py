"""Equal-output CPU timing on frozen FP32 triples. No page sources, text labels or GPUs."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import line_timing as old
import ensemble_search as search

check, digest, pinned = old.check, old.digest, old.replay.pilot.pinned
PLAN = search.PLAN[:4]*3
PRIOR = "f1e04dc0970f91ae12280d6de238811735225911047761ffd4b3780811d27c72"
SOURCES = {old: "58e8aaf9b53eeb06d3821162bf3715706cfddf4ec2c62e24eddca19daab9c064",
           search: "34acfae2f21124465ecb5bf1fa6876d1b33afd82f4a823a387105123266e46f1"}


def fingerprint(arrays):
    h = sha256()
    for group in arrays:
        for a in group:
            h.update(a.tobytes(order="C"))
    return h.hexdigest()


def prepare(lab):
    check(all(digest(Path(m.__file__)) == h for m, h in SOURCES.items()) and search.old is old.native,
          "Unrecognized timing module")
    history, startup, blocks, lm, portable = old.prepare(lab)
    check(history["cores"] == [4, 5, 6, 7] and history["prior"] == PRIOR, "Wrong machine plan or prior")
    folder = lab/"beam56/outputs"
    manifest = json.loads(pinned(folder/"summary.json", old.OUTPUTS))
    traces = pinned(folder/"traces.jsonl", manifest["outputs"]["traces"])
    expected = [json.loads(line)["raw"]["beam_lm"] for line in traces.splitlines()]
    start = perf_counter()
    prior = search.Prior(lm)
    startup["bounded_pack_seconds"] = perf_counter()-start
    check(prior.hash == prior.fingerprint() == PRIOR, "Wrong prior")
    start = perf_counter()
    mixtures = [search.mixture(b) for b in blocks]
    startup["mixture_cache_seconds"] = perf_counter()-start
    for x in mixtures:
        x.setflags(write=False)
    with old.native.compiled() as (control, _):
        ranks = [tuple(a[:, 1] for a in old.native.search(control, x, portable, 4)) for x in mixtures]
    winners = [row[0, :n[0]].tolist() for ids, sizes, _ in ranks for row, n in zip(ids, sizes, strict=True)]
    check(winners == expected and len(winners) == 702, "Portable search disagrees with Python")
    proof = dict(source=digest(Path(__file__)), input_proof=history, build=search.LIBRARY,
                 algorithm=search.NATIVE, plan=PLAN, extension_bounds=prior.bounds_sha256,
                 inputs=history["inputs"], mixtures=fingerprint([mixtures]),
                 winners=old.timing.pinned_output(winners), ranks=fingerprint(ranks), n=len(expected))
    return proof, blocks, mixtures, prior, startup


def stats(times, n):
    check(set(times) == set(search.ARMS) and all(len(a) == len(PLAN) and
          all(0 < t < float("inf") for t in a) for a in times.values()), "Incomplete or invalid timings")
    out = {}
    for t in ("1", "4"):
        a, b = times["scan"+t], times["bound"+t]
        ratios = [x/y for x, y in zip(a, b, strict=True)]
        out[t] = dict(seconds=[median(a), median(b)], lines_per_s=[n/median(a), n/median(b)],
                      ratios=ratios, median=median(ratios), fastest=max(ratios), slowest=min(ratios),
                      improved=sum(r > 1 for r in ratios))
    return out


def measure(lib, proof, blocks, mixtures, prior):
    totals = Counter()
    for x in mixtures:
        data = {}
        search.search(lib, x, prior, 1, counters=data)
        totals.update(data)
    check(totals["positions"] >= totals["row_bypass"]+totals["block_bypass"], "Invalid counters")
    result = {}
    for phase in ("winners", "ranks"):
        def run(key):
            mode, threads = key.startswith("scan"), int(key[-1])
            if phase == "winners":
                fn = search.decode_full_scan if mode else search.decode
                return [r for b in blocks for r in fn(lib, b, prior, threads)]
            return [search.search(lib, x, prior, threads, full_scan=mode) for x in mixtures]

        h = old.timing.pinned_output if phase == "winners" else fingerprint
        warm = {}
        times = {k: [] for k in search.ARMS}
        for order in (search.ARMS, *PLAN):
            for key in order:
                begin = perf_counter()
                values = run(key)
                elapsed = perf_counter()-begin
                check(h(values) == proof[phase], "Different output from reference")
                del values
                if key in warm:
                    times[key].append(elapsed)
                else:
                    warm[key] = elapsed
        result[phase] = dict(warm=warm, times=times, paired=stats(times, proof["n"]))
    check(old.timing.fingerprint(blocks) == proof["inputs"] and fingerprint([mixtures]) == proof["mixtures"]
          and prior.fingerprint() == PRIOR and sha256(prior.maxima).hexdigest() == proof["extension_bounds"],
          "Inputs mutated")
    return dict(counts=totals, phases=result)


def run(lab, folder, pin):
    check(folder.is_dir() and not folder.is_symlink() and not folder.stat().st_mode & 0o077
          and not any((p/".git").exists() for p in (folder.resolve(), *folder.resolve().parents)),
          "Use a private directory outside Git")
    lock = folder/"timing.lock"
    check({p.name for p in folder.iterdir()} == ({lock.name} if pin else set()), "Expected fresh timing folder")
    proof, blocks, mixtures, prior, startup = prepare(lab)
    if not pin:
        with lock.open("xb") as f:
            f.write(old.written(proof))
        return digest(lock)
    check(pinned(lock, pin) == old.written(proof), "Different study inputs")
    start = datetime.now(timezone.utc).isoformat()
    begin = perf_counter()
    with search.compiled() as (lib, build):
        startup["build_seconds"] = perf_counter()-begin
        observed = measure(lib, proof, blocks, mixtures, prior)
    path = folder/"timing.json"
    with path.open("xb") as f:
        f.write(old.written(dict(lock=pin, start=start, end=datetime.now(timezone.utc).isoformat(),
                                 build=build, startup=startup, **observed)))
    return digest(path)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--pin")
    args = cli.parse_args()
    print(run(args.lab, args.folder, args.pin))
