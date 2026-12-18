"""Exact CPU conversion and full winner timing on the same frozen handwriting emissions as 68."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import os
from pathlib import Path
from statistics import median
from time import perf_counter

if __package__:
    from . import ensemble68_timing as ref
else:
    import ensemble68_timing as ref
import mixture75 as candidate

check,digest,pinned,control = ref.check,ref.digest,ref.pinned,ref.search
ANCHOR = "82ad3d9a68e1d6fc59d6b35804d0e32ff4775e0a48c42416f128a89d3f2f698a"
PINS = {ref:"ec725b0eb60f8b7c2859b083da5086bc155e23b445b0150dbf69743f144df6bd",
        candidate:"7a924b2700cb3bd53a6736bc53533aa9059c83c3872ade3905a8463d4fa4d8a5"}
ARMS = ("old1","new1","old4","new4")
PLAN = tuple(tuple(ARMS[(start+j)%4] for j in (0,1,3,2)) for start in range(4))*3


def prepare(lab):
    check(candidate.control is control and all(digest(Path(m.__file__)) == h for m,h in PINS.items()),
          "Different implementation")
    proof, blocks, mixtures, prior, startup = ref.prepare(lab)
    check(pinned(lab/"ensemble68/timing.lock",ANCHOR) == ref.old.written(proof), "Different inputs or reference")
    identity = dict(source=digest(Path(__file__)), input_pin=ANCHOR, order=PLAN,
                    code={Path(m.__file__).name:h for m,h in PINS.items()}, proof=proof)
    return identity, blocks, mixtures, prior, startup


def sharded(batch, n):
    if n == 1:
        return control.mixture(batch)
    # Identical input validation and partitioning. Write into disjoint output slices.
    control.validate(batch)
    output = candidate.np.empty((len(batch),*batch.shape[2:]),dtype=candidate.np.float64)
    def part(start,end):
        output[start:end] = control._mixture(batch[start:end])
    candidate._shards(len(batch),n,part)
    return output


def stats(times, n):
    check(set(times) == set(ARMS) and all(len(values) == len(PLAN) and
          all(type(t) is float and 0 < t < float("inf") for t in values) for values in times.values()),
          "Incomplete or invalid timings")
    result = {}
    for k in ("1","4"):
        a,b = times["old"+k],times["new"+k]
        ratios = [x/y for x,y in zip(a,b,strict=True)]
        result[k] = dict(seconds=[median(a),median(b)], lines_per_s=[n/median(a),n/median(b)],
                         ratios=ratios, median=median(ratios), improved=sum(r>1 for r in ratios))
    return result


def measure(lib, proof, blocks, prior):
    # Check all rank records before the timed passes.
    for n in (1,4):
        mixed = [candidate.mixture(b,n) for b in blocks]
        check(ref.fingerprint([mixed]) == proof["mixtures"] and
              ref.fingerprint([control.search(lib,x,prior,n) for x in mixed]) == proof["ranks"],
              "Different mixtures or ranks")
        del mixed
    phases = {}
    for name in ("winners","mixtures"):
        def trial(key):
            threads = int(key[-1])
            new = key.startswith("new")
            if name == "winners":
                decode = candidate.decode if new else control.decode
                return [row for b in blocks for row in decode(lib,b,prior,threads)]
            mix = candidate.mixture if new else sharded
            return [mix(b,threads) for b in blocks]
        warm,times = {},{k:[] for k in ARMS}
        for order in (ARMS,*PLAN):
            for key in order:
                start = perf_counter()
                observed = trial(key)
                elapsed = perf_counter()-start
                evidence = (ref.old.timing.pinned_output(observed) if name == "winners"
                            else ref.fingerprint([observed]))
                check(evidence == proof[name], "Unequal output")
                del observed
                if key in warm:
                    times[key].append(elapsed)
                else:
                    warm[key] = elapsed
        phases[name] = dict(times=times,warm=warm,stats=stats(times,proof["n"]))
    check(ref.old.timing.fingerprint(blocks) == proof["inputs"] and prior.fingerprint() == ref.PRIOR
          and sha256(prior.maxima).hexdigest() == proof["extension_bounds"], "Inputs mutated")
    return phases


def run(lab,path,pin):
    check(path.is_dir() and path.absolute() == path.resolve() and not path.stat().st_mode & 0o077
          and path.stat().st_uid == os.getuid() and
          not any((p/".git").exists() for p in (path.resolve(),*path.resolve().parents)), "Use a private folder")
    lock = path/"timing.lock"
    check({p.name for p in path.iterdir()} == ({lock.name} if pin else set()), "Use a fresh directory")
    record, blocks, mixtures, prior, startup = prepare(lab)
    del mixtures
    if not pin:
        with lock.open("xb") as f:
            f.write(ref.old.written(record))
        return digest(lock)
    check(pinned(lock,pin) == ref.old.written(record), "Different study")
    start = datetime.now(timezone.utc).isoformat()
    tick = perf_counter()
    with control.compiled() as (lib,build):
        startup["build_seconds"] = perf_counter()-tick
        phases = measure(lib,record["proof"],blocks,prior)
    results = path/"timing.json"
    with results.open("xb") as stream:
        stream.write(ref.old.written(dict(lock=pin,start=start,end=datetime.now(timezone.utc).isoformat(),
                     build=build,startup=startup,phases=phases)))
    return digest(results)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("lab",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--pin")
    args=p.parse_args()
    print(run(args.lab,args.output,args.pin))
