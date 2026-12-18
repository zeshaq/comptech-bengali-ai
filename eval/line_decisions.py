"""Score sealed CTC variants, keeping each internal writer together across all decisions."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

if __package__:
    from . import line_decode as run
else:
    import line_decode as run
check, digest, order, pilot = run.check, run.digest, run.order, run.pilot

OUT = "0efbfebda72b6eb2f52ada257f3c9a29c512289471a7a0f8fdd5961e3fd7a7ab"
SCOPES = ("strict", "overlap", "all")


def verified(lab):
    folder = lab/"beam56/outputs"
    info = json.loads(pilot.pinned(folder/"summary.json", OUT))
    check(info["source"] == digest(Path(run.__file__)) and info["host"] == run.HOST
          and info["decoder"] == run.DECODER and info["trainer"] == run.beam.FIT_PIN
          and info["lock"] == run.LOCK and info["pilot"] == run.PILOT
          and set(info["outputs"]) == {*run.KEYS,"traces"}, "Unrecognized decoder")
    _, reports = run.emissions(lab)
    check(reports == info["gpu"], "Changed backing traces")
    paths = {k:folder/(k+".jsonl") for k in info["outputs"]}
    for k,path in paths.items():
        check(digest(path) == info["outputs"][k], "Changed decoding output")
    refs = pilot.reference(lab)
    traces = list(map(json.loads, paths.pop("traces").read_bytes().splitlines()))
    answers = {k:pilot.predictions(refs,path) for k,path in paths.items()}
    bad = Counter()
    for i,(r,trace) in enumerate(zip(refs.lines,traces,strict=True)):
        check(trace["slot"] == r.slot and trace["bucket"] == r.bucket
              and trace["raw"].keys() == answers.keys(), "Trace and reference order diverged")
        for key,raw in trace["raw"].items():
            ids, n = order.logical(raw)
            bad[key] += n
            check("".join(refs.characters[j-1] for j in ids) == answers[key][i], "Logical path drift")
    check(dict(bad) == info["markers"], "Lost malformed marker")
    return refs, answers


def units(text, raw, chars):
    counts = pilot.measure(text, raw, chars)
    gt = pilot.gcer.seg(pilot.normalized(text))
    hyp = pilot.gcer.seg(pilot.normalized(raw))
    _, matches = pilot.gcer.levenshtein_ops(gt,hyp)
    conj = tuple(bool(m) for g,m in zip(gt,matches,strict=True) if pilot.gcer.conj_class(g))
    check(sum(conj) == counts["conj_ok"] and len(conj) == counts["conj_ref"], "Bad conjunct alignment")
    return counts,conj


def transition(before, after, left, right):
    a, ma = left
    b, mb = right
    result = pilot.transitions(before,after,a,b)
    result.update(conj_gained=sum(y and not x for x,y in zip(ma,mb,strict=True)),
                  conj_lost=sum(x and not y for x,y in zip(ma,mb,strict=True)))
    check(result["conj_gained"]-result["conj_lost"] == b["conj_ok"]-a["conj_ok"], "Unbalanced changes")
    return result


def report(records, scope, pairs):
    """Pool matched hypotheses within a writer, including the repeated ensemble in pooled comparisons."""
    by_writer = defaultdict(pilot.counters)
    totals = pilot.counters()
    for line, answers, stats in records:
        if scope != "all" and line.strict != (scope == "strict"):
            continue
        for a,b in pairs:
            changes = transition(answers[a],answers[b],stats[a],stats[b])
            for group in (by_writer[line.folder],totals):
                for dst, values in zip(group,(stats[a][0],stats[b][0],changes),strict=True):
                    dst.update(values)
    folders = [by_writer[k] for k in sorted(by_writer)]
    s = pilot.summary(*totals)
    paired = s["paired"]
    paired["folder_ger"] = [a[1]["g_err"]-a[0]["g_err"] for a in folders]
    check(s["logical"]["n"] == s["reordered"]["n"] ==
          {"strict":564,"overlap":138,"all":702}[scope]*len(pairs), "Wrong denominators")
    return dict(baseline=s["logical"], treatment=s["reordered"], paired=paired,
                bootstrap=pilot.intervals(folders))


def score(lab):
    refs, texts = verified(lab)
    records = []
    for i,line in enumerate(refs.lines):
        answers = {k:v[i] for k,v in texts.items()}
        unique = {v:units(line.text,v,refs.characters) for v in set(answers.values())}
        records.append((line,answers,{k:unique[v] for k,v in answers.items()}))
    contrasts = dict(acoustic=[("greedy","beam")], language=[("beam","beam_lm")],
                     ensemble=[(k,"greedy") for k in run.HOST],
                     combined=[(k,"beam_lm") for k in run.HOST])
    for s in run.study.SEEDS:
        contrasts[f"acoustic-{s}"] = [(f"logical-{s}",f"beam-{s}")]
        contrasts[f"language-{s}"] = [(f"beam-{s}",f"beam_lm-{s}")]
    results = {scope:{k:report(records,scope,p) for k,p in contrasts.items()} for scope in SCOPES}
    archived = json.loads((lab/"scores/lines47.json").read_bytes())
    for scope in ("strict","all"):
        for s in run.study.SEEDS:
            check(results[scope][f"acoustic-{s}"]["baseline"] ==
                  archived["comparisons"][str(s)][scope]["logical"], "Pilot baseline mismatch")
    return dict(outputs=OUT, source=digest(Path(__file__)), primary="strict/acoustic/ger",
                pairs=contrasts, scopes=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("lab",type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.lab),allow_nan=False,sort_keys=True))
