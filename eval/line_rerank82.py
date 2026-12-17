"""Reorder only existing paths, replay all choices, then score the sealed readings on the workstation."""
import argparse
import json
import math
import os
from pathlib import Path
from time import perf_counter

if __package__:
    from . import line_candidates82 as paths, line_rerank82_metrics as metrics
else:
    import line_candidates82 as paths
    import line_rerank82_metrics as metrics

check, encode, sha = paths.check, paths.encode, paths.sha
pilot, old, digest = paths.pilot, paths.old, paths.digest
BASE = "525a156b1153102bd98ac56b905feaeafa47314788ed960cb065d977ac634b5c"
SCORER = "c6b2f5e1a6838f527a5c6e76f8023a18364b12d0092924a5f82764c979bfd6aa"
ARMS = ("original", "blend", "neural")
LINES = 8


def decision(row, logq):
    """Log probabilities for one line. Never form probability ratios or exponentiate a positive number."""
    scores = {k: [] for k in ARMS}
    check(type(logq) is list and len(logq) == 16, "Missing predictions")
    for start, p, q in zip(row["scores"], row["logp"], logq, strict=True):
        check(type(q) is list and len(p) == len(q) and all(type(x) is float and -math.inf < x <= 0
              for x in q), "Bad neural prior")
        delta = [y-x for x,y in zip(p,q,strict=True)]
        mixed = [max(0.,d)+math.log1p(math.exp(-abs(d)))-math.log(2.) for d in delta]
        scores["original"].append(start)
        scores["blend"].append(start+.20*math.fsum(mixed))
        scores["neural"].append(start+.20*math.fsum(delta))
    check(all(math.isfinite(x) for values in scores.values() for x in values), "Invalid path score")
    chosen = {k: max(range(len(v)), key=v.__getitem__) for k,v in scores.items()}
    check(chosen["original"] == 0, "Wrong original rank")
    return dict(bucket=row["bucket"], slot=row["slot"], logq=logq, chosen=chosen, scores=scores)


def logical(options):
    return [old.replay.order.logical(raw)[0] for raw in options]


def decode(rows, entries):
    """Recheck arithmetic and trace each selected reading to its raw candidate rank."""
    selections = {k: [] for k in ARMS}
    outputs = {k: [] for k in ARMS}
    for row, entry in zip(rows, entries, strict=True):
        check(encode(entry) == encode(decision(row, entry["logq"])), "Choice or score mismatch")
        for arm, j in entry["chosen"].items():
            selections[arm].append(j)
            ids, _ = old.replay.order.logical(row["paths"][j])
            outputs[arm].append(dict(bucket=row["bucket"], slot=row["slot"], ids=ids))
    return selections, {k: old.replay.serialize(v) for k,v in outputs.items()}


def evaluate(rows, models, net):
    # Fixed groups of eight complete lines keep the 16 ranks adjacent.
    entries = []
    for i in range(0, len(rows), LINES):
        group = rows[i:i+LINES]
        targets = [bytes(seq) for row in group for seq in row["paths"]]
        scores = net.log_probabilities(models, net.matrix(targets)).tolist()
        for j, row in enumerate(group):
            q = [x[:len(ids)] for x,ids in zip(scores[16*j:16*(j+1)], row["paths"], strict=True)]
            entries.append(decision(row, q))
    return entries


def program():
    check(metrics.ARMS == ARMS and digest(Path(metrics.__file__)) == SCORER, "Different scorer")
    return {p.name:digest(p) for p in (Path(__file__), Path(paths.__file__), Path(metrics.__file__))}


def proof(model_pin, candidate_pin, entries, outputs):
    return dict(sources=program(), models=model_pin, candidates=candidate_pin, rows=len(paths.SLOTS),
                batch_lines=LINES, decisions=sha(entries), outputs={a:sha(data) for a,data in outputs.items()})


def locked(folder, pin, receipt, entries, outputs):
    actual = paths.seal.document(folder/"choices.lock", pin)
    check(encode(dict(receipt, seconds=actual["seconds"])) == encode(actual) and
          all(type(t) is float and 0 < t < math.inf for t in actual["seconds"].values()) and
          paths.pinned(folder/"decisions.jsonl", actual["decisions"]) == entries, "Changed decision receipt")
    for arm in ARMS:
        check(paths.pinned(folder/(arm+".jsonl"), actual["outputs"][arm]) == outputs[arm],
              "Changed logical selection")
    return actual


def rank(lab, models, candidates, choices=None):
    """Run and independently replay all neural logits without looking up a single reference."""
    import fit_prior82 as fit
    fit.setup()
    folder = lab/"rerank82"
    if choices is None:
        check(not any(os.path.lexists(folder/f) for f in
              ("choices.lock", "decisions.jsonl", *(k+".jsonl" for k in ARMS))), "Use fresh output paths")
    program()
    begin = perf_counter()
    manifest = paths.model_lock(folder, models)
    states, verified = fit.verify(folder, manifest["pins"])
    check(verified == manifest and fit.beam is old.beam, "Wrong neural models")
    load = perf_counter()-begin
    rows, _ = paths.frozen(lab, models, candidates)
    tick = perf_counter()
    entries = evaluate(rows, states, fit.net)
    elapsed = perf_counter()-tick
    _, outputs = decode(rows, entries)
    data = old.replay.serialize(entries)
    receipt = proof(models, candidates, data, outputs)
    gold = paths.seal.document(lab/"combined77/gold.json", paths.GOLD)
    check(receipt["outputs"]["original"] == gold["logical"], "Wrong archived control")
    if choices:
        locked(folder, choices, receipt, data, outputs)
        return choices
    fit.write(folder/"decisions.jsonl", data)
    for arm in ARMS:
        fit.write(folder/(arm+".jsonl"), outputs[arm])
    return fit.write(folder/"choices.lock", encode(dict(receipt, seconds=dict(load=load, rank=elapsed))))


def score(lab, models, candidates, choices):
    folder = lab/"rerank82"
    # A separate full scan verifies every path and FP64 score against the bounded search.
    paths.run(lab, models, candidates)
    rows, stage = paths.frozen(lab, models, candidates)
    sealed = paths.seal.document(folder/"choices.lock", choices)
    data = paths.pinned(folder/"decisions.jsonl", sealed["decisions"])
    entries = [json.loads(x, object_pairs_hook=pilot.unique) for x in data.splitlines()]
    check(data == old.replay.serialize(entries), "Different entry format")
    selected, outputs = decode(rows, entries)
    locked(folder, choices, proof(models, candidates, data, outputs), data, outputs)
    previous = json.loads(paths.pinned(lab/"scores/variation61.json", BASE))
    check(previous["emission_pin"] == paths.EMIT and
          previous["decoders"]["both"]["native"]["files"]["prior"] == sealed["outputs"]["original"],
          "Different baseline")
    refs = pilot.reference(lab)
    texts = [["".join(refs.characters[i-1] for i in seq) for seq in logical(r["paths"])] for r in rows]
    for k, ranks in selected.items():
        check(pilot.predictions(refs, folder/(k+".jsonl")) == [v[j] for v,j in zip(texts, ranks, strict=True)],
              "Choice and path disagree")
    result = metrics.score(refs, texts, selected)
    for scope, values in result["scopes"].items():
        check(encode(values["arms"]["original"]) == encode(previous["scopes"][scope]["prior"]["arms"]["both"]),
              "Different study 61 score")
    return dict(result, baseline=BASE, stage=stage, choices=choices, receipt=sealed)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("action", choices=("rank", "replay", "score"))
    cli.add_argument("lab", type=Path)
    cli.add_argument("--models", required=True)
    cli.add_argument("--candidates", required=True)
    cli.add_argument("--choices")
    args = cli.parse_args()
    check((args.action == "rank") == (args.choices is None), "Pass the prior choices for replay and scoring")
    if args.action == "score":
        result = score(args.lab, args.models, args.candidates, args.choices)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    else:
        print(rank(args.lab, args.models, args.candidates, args.choices))
