"""Fit five independent pairs of spacing confidence heads, then score a sealed test report."""
import argparse
from collections import Counter, defaultdict
import math
import os
from pathlib import Path

import line_confidence as lc
import printed_confidence as pc
import printed_evidence as ev
from printed_evidence import digest, private, ratio, read, require

STAGE = "d341b7fd6e9c7699187aa76cf3c8fc744cb4ba5269edf290e4906989c6c9c509"
VERSION = "spacing-confidence-1"
ARMS = ("parent", "narrow", "relative", "local", "context")
THRESHOLDS = (.90, .99)
WORD_FIELDS = ("gold emitted matched missed extra blank_regions empty_regions correct wrong_matched "
               "missed_digit digit_emit digit_emit_wrong digit_words digit_exact digit_value digit_script_only "
               "leading_words leading_exact leading_value dropped_zero unexpected_digit_words").split()
LINE_FIELDS = ("images positive blank line_emitted exact no_line blank_emitted blank_correct extent_loss").split()
pack, parse = pc.pack, pc.parse


def features(row):
    """Discard gap magnitudes, even on routes where all logits came from a single head."""
    lc.partition(row)  # validate the original (including finite logits) before replacing its margins
    signed = [[a, b, 1 if z >= 0 else -1] for a, b, z in row["gaps"]]
    words, line = lc.features(dict(row, gaps=signed))
    if line is None:
        return [], None
    height = line["line_height"]
    selected, rejected = [], [0.] * len(words)
    for a, b, decision in signed:
        width = (b - a) / height
        if decision > 0:
            selected.append(width)
        else:
            i = len(selected)
            rejected[i] = max(width, rejected[i])
    for i, word in enumerate(words):
        del word["neighboring"], word["internal"]
        word.update(min_adjacent_width=min(selected[max(i-1, 0):i+1], default=0.),
                    max_internal_width=rejected[i])
    del line["worst_cut"], line["weakest_inside"]
    line.update(min_cut_width=min(selected, default=0.), max_rejected_width=max(rejected))
    return words, line


def fit_heads(refs, rows):
    word_x, word_y, line_x, line_y = [], [], [], []
    for ref, row in zip(refs, rows, strict=True):
        words, line = features(row)
        hits, exact, _ = lc.targets(ref, row)
        word_x.extend(words)
        word_y.extend(hits)
        if line is not None:
            line_x.append(line)
            line_y.append(exact)
    return dict(word=lc.fit_head(word_x, word_y), line=lc.fit_head(line_x, line_y))


def apply(heads, row):
    words, line = features(row)
    return ([lc.estimate(heads["word"], w) for w in words],
            lc.estimate(heads["line"], line) if line is not None else None)


def checked(path, expected):
    raw = read(path)
    require(digest(raw) == expected, "Unapproved or changed " + path.name)
    return raw


def canonical(raw):
    obj = parse(raw)
    require(pack(obj) == raw, "Expected canonical evidence")
    return obj


def observations(folder, arm, checksum, timing, items, cfg):
    private(folder)
    info = canonical(checked(folder / "summary.json", checksum))
    require(info["arm"] == arm and info["input_sha256"] == cfg["inputs_sha256"]
            and info["n"] == cfg["images"] and all(info[k] == timing[k] for k in
                ("regions", "gaps", "observations_sha256", "predictions_sha256")), "Observer mismatch")
    raw = checked(folder / "observations.jsonl", info["observations_sha256"])
    rows = [parse(line) for line in raw.splitlines()]
    require(b"".join(map(pack, rows)) == raw and len(rows) == len(items)
            and sum(len(r["words"]) for r in rows) == info["regions"]
            and sum(len(r["gaps"]) for r in rows) == info["gaps"], "Incomplete observations")
    projection = []
    for row, item in zip(rows, items, strict=True):
        lc.partition(row)
        require({k: row[k] for k in ev.IDENTITY} == item, "Unexpected image or order")
        projection.append(pack(dict(item, words=row["words"])))
    require(digest(b"".join(projection)) == info["predictions_sha256"], "Prediction mismatch")
    proof = {k: info[k] for k in ("observations_sha256", "predictions_sha256", "regions", "gaps")}
    return dict(proof, summary_sha256=checksum), rows


def load(stage, runs, report, report_sha, split):
    """The primary report vouches for observer and image checks. Independently bind every row."""
    for folder in (stage, runs, report.parent):
        private(folder)
    approved = canonical(checked(report, report_sha))
    receipt = approved["receipt"]
    require(split in ("fit", "test") and receipt["stage"] == STAGE and receipt["split"] == split
            and all(set(a) == set(ARMS) for a in (receipt["summaries"], approved["timing"], approved["metrics"])),
            "Wrong report scope")
    cfg = parse(checked(stage / "summary.json", STAGE))["splits"][split]
    base = stage / split
    private(base)
    private(base / "inputs")
    items = [parse(s) for s in checked(base / "inputs/manifest.jsonl", cfg["inputs_sha256"]).splitlines()]
    require(len(items) == cfg["images"] == len({r["id"] for r in items}), "Incomplete input inventory")
    evidence, rows = {}, {}
    for arm in ARMS:
        folder = runs / f"spacing40-{split}-{arm}"
        evidence[arm], rows[arm] = observations(folder, arm, receipt["summaries"][arm],
                                                approved["timing"][arm], items, cfg)
        totals = approved["metrics"][arm]["all"]
        require(totals["images"] == len(items) and totals["gold"] == cfg["words"]
                and totals["blank"] == cfg["blanks"] and totals["emitted"] == evidence[arm]["regions"],
                "Primary and observed counts differ")
        evidence[arm]["primary"] = {k: totals[k] for k in
                                    ("missed", "extra", "wrong", "localized_exact", "line_joint")}
    refs = [parse(s) for s in checked(base / "manifest.jsonl", cfg["manifest_sha256"]).splitlines()]
    require(len(refs) == len(items) and len({r["group"] for r in refs}) == cfg["groups"]
            and sum(len(r["words"]) for r in refs) == cfg["words"] and sum(r["blank"] for r in refs) == cfg["blanks"]
            and all({k: r[k] for k in ev.IDENTITY} == item for r, item in zip(refs, items, strict=True)),
            "Reference inventory mismatch")
    return dict(split=split, report_sha256=report_sha, arms=evidence), refs, rows


def scripts():
    return {**pc.scripts(), Path(__file__).name: digest(read(Path(__file__)))}


def fit(stage, runs, report, report_sha, model):
    import numpy as np
    private(model.parent)
    require(not model.exists() and not model.is_symlink(), "Use a fresh model path")
    proof, refs, rows = load(stage, runs, report, report_sha, "fit")
    heads = {arm: fit_heads(refs, rows.pop(arm)) for arm in ARMS}
    for arm, pair in heads.items():
        primary = proof["arms"][arm]["primary"]
        require(pair["word"]["correct"] == primary["localized_exact"]
                and pair["line"]["correct"] <= primary["line_joint"], "Training target mismatch")
    raw = pack(dict(version=VERSION, stage=STAGE, fit=proof, code=scripts(), numpy=np.__version__, heads=heads))
    ev.write(model, raw)
    counts = {a: {k: {n: head[n] for n in ("n", "correct", "steps")} for k, head in pair.items()}
              for a, pair in heads.items()}
    return dict(model_sha256=digest(raw), fit_report_sha256=report_sha, samples=counts)


def regions(gold, words, match, scores):
    """Every reference and prediction enters once, including orphan and missing regions."""
    recovered = set(match.values())

    def counts(i, j):
        want = gold[i]["text"] if i is not None else ""
        got = words[j]["text"] if j is not None else ""
        located = i is not None and j is not None
        c = ev.digit_counts(want, got)
        c.update(gold=int(i is not None), emitted=int(j is not None), matched=int(located),
                 missed=int(j is None), extra=int(i is None), blank_regions=int(not gold),
                 empty_regions=int(j is not None and not got), correct=int(located and want == got),
                 wrong_matched=int(located and want != got), missed_digit=int(j is None and bool(ev.digits(want))),
                 digit_emit=int(bool(ev.digits(got))),
                 digit_emit_wrong=int(bool(ev.digits(got)) and want != got))
        return c

    for j, p in enumerate(scores):
        yield p, counts(match.get(j), j)
    for i in range(len(gold)):
        if i not in recovered:
            yield None, counts(i, None)


def scopes(ref):
    yield "all"
    n = len(ref["words"])
    if not n:
        yield "blank"
        return
    yield ref["spacing"]
    if n == 1:
        yield "single"
    elif ref["spacing"] == "regular":
        yield "multi/regular"
    if n >= 3 and ref["spacing"] != "uneven":
        yield "long/" + ref["spacing"]


def partition_name(p, threshold):
    if p is None:
        return "absent"
    return "retained" if p >= threshold else "rejected"


def fields(c, unit):
    """Preserve explicit zero counts even when no item passed the threshold."""
    keys = WORD_FIELDS if unit == "word" else WORD_FIELDS + LINE_FIELDS
    require(c.keys() <= set(keys), "Unaccounted risk term")
    return {k: c[k] for k in keys}


def diagnostics(c, all_counts, unit):
    """Risk conditional on emitting. Missed references are accounted separately."""
    if unit == "line":
        n, hits = c["line_emitted"], c["exact"]
        eligible, total = c["positive"], all_counts["positive"]
    else:
        n, hits = c["emitted"], c["correct"]
        eligible, total = c["gold"], all_counts["gold"]
    return dict(fields(c, unit), errors=n-hits, risk=ratio(n-hits, n), share_of_gold=ratio(eligible, total),
                correct_per_gold=ratio(hits, total), digit_errors=c["digit_words"]-c["digit_exact"],
                value_errors=c["digit_words"]-c["digit_value"],
                digit_risk=ratio(c["digit_words"]-c["digit_exact"], c["digit_words"]),
                digit_emit_risk=ratio(c["digit_emit_wrong"], c["digit_emit"]))


def evaluate(refs, rows, predictions, intervals=True):
    """Predictions contain only word probabilities and one optional whole-line probability."""
    totals = defaultdict(Counter)
    buckets = defaultdict(Counter)
    samples = defaultdict(list)
    groups = defaultdict(lambda: [0, 0, 0., 0., 0.])
    for ref, row, (scores, p_line) in zip(refs, rows, predictions, strict=True):
        gold, words = ref["words"], row["words"]
        hits, exact, match = lc.targets(ref, row)
        require((exact is None) == (p_line is None) and len(scores) == len(words), "Score count mismatch")
        vector = groups[ref["group"]]
        sets = tuple(scopes(ref))
        events = list(regions(gold, words, match, scores))
        counts = Counter(images=1, positive=int(bool(gold)), blank=int(not gold),
                         line_emitted=int(bool(words)), exact=int(bool(exact)), no_line=int(bool(gold) and not words),
                         blank_emitted=int(not gold and bool(words)), blank_correct=int(not gold and not words),
                         extent_loss=int(bool(gold) and len(words) == len(gold) and all(hits)
                                         and all(i == j for i, j in match.items()) and not exact))
        for _, event in events:
            counts.update(event)
        require(counts["correct"] == sum(hits) and counts["gold"] == len(gold)
                and counts["emitted"] == len(words), "Unexpected alignment")
        raw = [w["score"] for w in words]
        for ctc, p, ok in zip(raw, scores, hits, strict=True):
            vector[0] += 1
            vector[2] += (p-ok)**2 - (ctc-ok)**2
            for name in sets:
                samples[name, "word_raw"].append((ctc, ok))
                samples[name, "word_estimate"].append((p, ok))
        if raw:
            product, minimum = math.prod(raw), min(raw)
            vector[1] += 1
            vector[3] += (p_line-exact)**2 - (product-exact)**2
            vector[4] += (p_line-exact)**2 - (minimum-exact)**2
            for name in sets:
                samples[name, "line_product"].append((product, exact))
                samples[name, "line_minimum"].append((minimum, exact))
                samples[name, "line_estimate"].append((p_line, exact))
        for name in sets:
            totals[name].update(counts)
            for t in THRESHOLDS:
                buckets[name, t, "line", partition_name(p_line, t)].update(counts)
                for p, event in events:
                    buckets[name, t, "word", partition_name(p, t)].update(event)

    results = {}
    for name, c in totals.items():
        metrics = {k: pc.reliability(samples[name, k], c["gold" if k.startswith("word") else "positive"])
                   for k in ("word_raw", "word_estimate", "line_product", "line_minimum", "line_estimate")}
        selective = {}
        for t in THRESHOLDS:
            methods = {}
            for unit in ("word", "line"):
                states = {s: diagnostics(buckets[name, t, unit, s], c, unit)
                          for s in ("retained", "rejected", "absent")}
                selected = metrics[unit + "_estimate"]["selected"][str(t)]
                require(states["retained"]["errors"] == selected["errors"]
                        and states["retained"]["risk"] == selected["risk"], "Unaccounted selected errors")
                methods[unit] = states
            selective[str(t)] = methods
        results[name] = dict(counts=fields(c, "line"), calibration=metrics, selective=selective)
    return dict(groups=len(groups), scopes=results,
                brier_delta_95=pc.brier_differences(groups) if intervals else None)


def score(stage, runs, report, report_sha, model, model_sha):
    # Open no test material until all ten heads and the externally reviewed lock are bound.
    private(model.parent)
    artifact = canonical(checked(model, model_sha))
    require(artifact["version"] == VERSION and artifact["stage"] == STAGE and artifact["code"] == scripts()
            and artifact["fit"]["split"] == "fit" and set(artifact["fit"]["arms"]) == set(ARMS)
            and set(artifact["heads"]) == set(ARMS)
            and all(set(pair) == {"word", "line"} for pair in artifact["heads"].values()),
            "Unexpected confidence fit")
    proof, refs, rows = load(stage, runs, report, report_sha, "test")
    results = {}
    for arm in ARMS:
        observed = rows.pop(arm)
        predictions = [apply(artifact["heads"][arm], row) for row in observed]
        results[arm] = evaluate(refs, observed, predictions)
        c = results[arm]["scopes"]["all"]["counts"]
        require(proof["arms"][arm]["primary"] == dict(missed=c["missed"], extra=c["extra"],
                wrong=c["wrong_matched"], localized_exact=c["correct"], line_joint=c["exact"]+c["extent_loss"]),
                "Primary and confidence targets differ")
    return dict(version=VERSION, stage=STAGE, model_sha256=model_sha, code=scripts(),
                fit_report_sha256=artifact["fit"]["report_sha256"], test=proof, results=results)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cmds = parser.add_subparsers(dest="action", required=True)
    for name in ("fit", "score"):
        cmd = cmds.add_parser(name, allow_abbrev=False)
        for path in ("stage", "runs", "report", "model"):
            cmd.add_argument(path, type=Path)
        cmd.add_argument("--report-sha", required=True)
        if name == "score":
            cmd.add_argument("--model-sha", required=True)
    args = vars(parser.parse_args())
    action = args.pop("action")
    result = (fit if action == "fit" else score)(**args)
    print(pack(result).decode(), end="")


if __name__ == "__main__":
    main()
