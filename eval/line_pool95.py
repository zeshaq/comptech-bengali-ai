"""Frozen CTC search, candidate expansion and exact alignment scoring on cached study 61 triples."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

if __package__:
    from . import line_candidates82 as path82
else:
    import line_candidates82 as path82

old, search, weights = path82.old, path82.search, path82.weights80
check, digest, encode, seal = path82.check, path82.digest, path82.encode, path82.seal
CANDIDATES = "193095446a5e79bc61db33af975ca8ce0bd7661ad4fb7d6dfec2099335504501"
MODELS = "0672b6412f392384d2365b6c1340a714e745b1cf1d3dec01c945185f478d3f43"
BASELINE = "525a156b1153102bd98ac56b905feaeafa47314788ed960cb065d977ac634b5c"
PLAN = "914ed1b9ffe784a864eb49334b4a95d1518b3eed88bfc1af225d7b73b8084055"
DEPENDENCIES = {
    **path82.PINS,
    path82: "b42c03abca252e17280785b0f968c3161bd453a582c6b79c3908f11e6601ae31",
    search: "34acfae2f21124465ecb5bf1fa6876d1b33afd82f4a823a387105123266e46f1",
    old.beam: "424d699c057a20008ba8b4cadb8b32c51f6ca9e3089143d5353e21d5e5648a2a",
    path82.mixture: "7a924b2700cb3bd53a6736bc53533aa9059c83c3872ade3905a8463d4fa4d8a5",
}


def sources():
    here = Path(__file__).resolve().parent
    check(all(digest(Path(m.__file__)) == pin for m, pin in DEPENDENCIES.items())
          and digest(seal.CODE/"POOL95.md") == PLAN and search.old is old.native
          and np.__version__ == "2.5.5", "Changed comparison or search code")
    paths = [here/"line_pool95.py", here/"line_pool95_metrics.py", here/"line_rerank82_metrics.py",
             seal.CODE/"ctc95.py", seal.CODE/"ctc95.cpp", seal.CODE/"POOL95.md",
             *(Path(m.__file__) for m in DEPENDENCIES)]
    return {p.name: digest(p) for p in paths}


def source_pin():
    return sha256(encode(sources())).hexdigest()


def union(records, slot):
    """Keep the first raw occurrence, preserving all four unmerged search rankings."""
    check(len(records) == 4, "Expected the frame mixture and three seeds")
    ids, ranks = {}, []
    for record in records:
        path82.inspect(record, slot)
        indexes = []
        for seq in record["paths"]:
            check(len(seq) + sum(a == b for a, b in zip(seq, seq[1:])) <= slot[0]//4,
                  "Candidate cannot occur in this many frames")
            indexes.append(ids.setdefault(bytes(seq), len(ids)))
        ranks.append(indexes)
    check(16 <= len(ids) <= 64 and ranks[0] == list(range(16)), "Changed rank order")
    return list(map(list, ids)), ranks


def choose(logp, prior):
    """In both pools break ties by earlier insertion into the union."""
    n = len(prior)
    check(16 <= n <= 64 and logp.shape == (4, n) and logp.dtype == np.float64
          and np.isfinite(logp).all() and logp.max() < 1e-8 and all(map(math.isfinite, prior)),
          "Invalid log likelihoods")
    first = [math.fsum([float(logp[3, i]), term]) for i, term in enumerate(prior)]
    second = [math.fsum([math.fsum(logp[:3, i])/3, term]) for i, term in enumerate(prior)]

    def best(values, stop):
        return max(range(stop), key=values.__getitem__)

    choices = dict(original=0, frame16=best(first, 16), sequence16=best(second, 16),
                   frame=best(first, n), sequence=best(second, n))
    return dict(frame=first, sequence=second, choices=choices)


def rank(slot, lists, traces, lm, compute):
    paths, ranks = union(lists, slot)
    priors = []
    for path in paths:
        seq = bytes(path)
        priors.append(math.fsum(float(lm.weights(seq[:j])[c-1]) for j, c in enumerate(seq)))
    check(traces.shape == (4, slot[0]//4, 165), "Different width or seed count")
    ctc = compute(traces, paths)
    scores = [row["scores"] for row in lists]
    # Reinstating the probability of every alignment cannot lower a search path's score.
    for row, positions, scores_ in zip((3, 0, 1, 2), ranks, scores, strict=True):
        check(all(ctc[row, j]+priors[j]+1e-8 >= value for j, value in zip(positions, scores_, strict=True)),
              "Forward mass smaller than prefix-pruned mass")
    return dict(bucket=slot[0], slot=slot[1], paths=paths, ranks=ranks, scores=scores,
                ctc=ctc.tolist(), prior=priors, **choose(ctc, priors))


def trace(batch):
    search.validate(batch)
    # Keep the original mixture arithmetic untouched.
    full = np.empty((len(batch), 4, *batch.shape[2:]), dtype=np.float64)
    full[:, 3] = path82.mixture.mixture(batch, 4)
    for i, row in enumerate(batch):
        for j, member in enumerate(row):
            full[i, j] = old.beam.log_probs(member)
    return full


def generate(lab, full=False):
    import ctc95
    start = perf_counter()
    check(type(full) is bool and Path(ctc95.__file__).resolve() == seal.CODE/"ctc95.py",
          "Different forward scorer")
    code = sources()
    original, _ = path82.frozen(lab, MODELS, CANDIDATES)
    gold = seal.document(lab/"combined77/gold.json", path82.GOLD)
    manifest = old.evidence(lab, path82.LOCK, path82.EMIT)
    batches = old.triples(lab, manifest, "both")
    lm, _, prior = weights.load(lab/"prior80/weights.bin", audit=True)
    signature = old.timing.timing.fingerprint
    check(manifest["prior"] == prior.hash == old.PRIOR and gold["archive"] == path82.EMIT
          and gold["lock"] == path82.LOCK and signature(batches) == gold["triples"],
          "Changed cached observations or language weights")
    rows, timing = [], dict(traces=0., search=0., ranking=0.)
    threads = 1 if full else 4
    with search.compiled() as (beam, _), ctc95.compiled() as (forward, build):
        timing["setup"] = perf_counter()-start

        def likelihood(logp, paths):
            return ctc95.likelihood(forward, logp, paths, threads)

        for batch in batches:
            tick = perf_counter()
            streams = trace(batch)
            timing["traces"] += perf_counter()-tick
            tick = perf_counter()
            ranked = [search.search(beam, np.ascontiguousarray(streams[:, i]), prior, threads,
                                    full_scan=full) for i in (3, 0, 1, 2)]
            timing["search"] += perf_counter()-tick
            tick = perf_counter()
            for j in range(len(batch)):
                slot = path82.SLOTS[len(rows)]
                lists = [path82.packed(slot, data[j], sizes[j], scores[j], lm)
                         for data, sizes, scores in ranked]
                check(encode(lists[0]) == encode(original[len(rows)]), "Original ranking or score drift")
                rows.append(rank(slot, lists, streams[j], lm, likelihood))
            timing["ranking"] += perf_counter()-tick
    check(len(rows) == 702 and signature(batches) == gold["triples"] and code == sources(),
          "Incomplete enumeration or changed observations")
    raw = b"".join(map(encode, rows))
    receipt = dict(sources=code, original=CANDIDATES, baseline=BASELINE, lock=path82.LOCK,
                   archive=path82.EMIT, triples=gold["triples"], prior=prior.hash,
                   search=search.LIBRARY, forward=build["binary"], rows=len(rows),
                   paths=sum(len(r["paths"]) for r in rows), sizes=sorted({len(r["paths"]) for r in rows}),
                   decisions=sha256(raw).hexdigest(), bytes=len(raw))
    timing["total"] = perf_counter()-start
    return rows, raw, receipt, dict(seconds=timing, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                    threads=threads, full_scan=full)


def run(lab, source, pin=None):
    """Full scan and single-thread replay must reproduce every decision before scoring."""
    path82.private(lab, True)
    folder = lab/"pool95"
    state, path = folder/"summary.json", folder/"choices.jsonl"
    score_path = lab/"scores/pool95.json"
    path82.private(score_path.parent, True)
    check(not os.path.lexists(score_path) and source_pin() == source, "Different analysis or result already present")
    if pin is None:
        check(not os.path.lexists(folder), "Use a new output directory")
        _, raw, receipt, runtime = generate(lab)
        check(source_pin() == source, "Source changed during ranking")
        folder.mkdir(mode=0o700)
        check(old.save(path, raw) == receipt["decisions"], "Different saved decisions")
        return old.save(state, encode(dict(receipt, runtime=runtime, source_pin=source)))
    path82.private(folder, True)
    for f in (state, path):
        path82.private(f)
        check(f.stat().st_nlink == 1, "Linked output")
    doc = seal.document(state, pin)
    check({x.name for x in folder.iterdir()} == {"choices.jsonl", "summary.json"}
          and doc["source_pin"] == source and doc["runtime"]["threads"] == 4
          and doc["runtime"]["full_scan"] is False, "Unexpected first pass")
    rows, raw, receipt, replay = generate(lab, full=True)
    check(encode(dict(receipt, runtime=doc["runtime"], source_pin=source)) == encode(doc)
          and path82.pinned(path, receipt["decisions"]) == raw, "Different CTC decisions or scores")
    if __package__:
        from . import line_pool95_metrics as metrics
    else:
        import line_pool95_metrics as metrics
    check(source_pin() == source and Path(metrics.__file__).resolve() == Path(__file__).with_name(
          "line_pool95_metrics.py").resolve(), "Different scoring source")
    previous = json.loads(path82.pinned(lab/"scores/variation61.json", BASELINE))
    check(previous["emission_pin"] == path82.EMIT, "Changed baseline archive")
    refs = path82.pilot.reference(lab)
    arms = {k: [row["choices"][k] for row in rows] for k in metrics.ARMS}
    result = metrics.score(refs, [r["paths"] for r in rows], arms)
    for scope, values in result["scopes"].items():
        check(encode(values["arms"]["original"]) == encode(previous["scopes"][scope]["prior"]["arms"]["both"]),
              "Different archived counts")
    check(digest(state) == pin and digest(path) == receipt["decisions"] and source_pin() == source,
          "Changed evidence during scoring")
    return old.save(score_path, encode(dict(result, pin=pin, first=doc, replay=replay)))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("--source", required=True)
    cli.add_argument("--pin")
    print(run(**vars(cli.parse_args())))
