"""Study 94. Count full-string agreements, including mistakes shared across readers.

The caller authenticates all inputs, boxes and per-capture membership in study 86.
Apply the original OCR placement test under both views. A refusal never rescues
a wrong answer and a token on a control never earns credit.
"""
from collections import Counter, defaultdict
from decimal import Decimal

import numpy as np

if __package__:
    from . import print_amounts86_metrics as old, reader_amount94 as observer
else:
    import print_amounts86_metrics as old
    import reader_amount94 as observer

check, ev = old.check, old.ev
PRIMARY = ("marks", "tight", "amount")
EVENTS = ("joint_exact", "shared_wrong", "recovery")
PARTS = ("joint_exact", "located_wrong_agreement", "misplaced_agreement", "recovery",
         "challenge", "other", "inconclusive")
ATTRIBUTED = ("shared_wrong", "high_wrong", "recovery", "unanimous_wrong")
HIGH = Decimal(".99")
DRAWS, SEED = 5000, 9401


def scopes(row):
    name = row["view"]
    yield name
    yield name+"/capture/"+row["capture"]
    if name in old.SINGLE:
        yield name+"/format/"+row["format"]
        yield name+"/script/"+row["script"]


def record(table, keys, counts, group, distinct):
    for scope in keys:
        out = table.setdefault(scope, Counter())
        out.update(counts)
        for event in ATTRIBUTED:
            if event in counts:
                sources = distinct[id(out), event]
                if counts[event]:
                    sources.add(group)
                out[event+"_sources"] = len(sources)


def positioned(boxes, ref):
    return bool(boxes and ev.iou(boxes[0], ref["words"][0]["box"])*2 >= 1)


def shape(ref, boxes, reading):
    token, reason = reading["token"], reading["reason"]
    field = ref["view"] in old.SINGLE
    literal = field and token == ref["words"][0]["text"]
    result = Counter(n=1, token=int(bool(token)), outside=int(not field and bool(token)),
                     exact=int(literal), located_exact=int(literal and positioned(boxes, ref)))
    result.update({k: int(k == reason) for k in observer.REASONS})
    check(result["token"]+sum(result[k] for k in observer.REASONS) == 1, "Expected one shape outcome")
    return result


def compare(ref, words, token):
    field = ref["view"] in old.SINGLE
    check(len(words) <= 1, "Unexpected cuts")
    text = ev.nfc(words[0]["text"]) if words else ""
    out = Counter(n=1, region=len(words), empty_text=int(bool(words) and not text),
                  token=int(bool(token)), outside=int(not field and bool(token)))
    if not field:
        return out
    want = ref["words"][0]["text"]
    located = positioned([word["box"] for word in words], ref)
    eligible = bool(token and text)
    match = eligible and token == text
    wrong = match and token != want
    exact = located and text == want
    if not eligible:
        event = "inconclusive"
    elif match:
        event = ("joint_exact" if exact else "located_wrong_agreement") if located else "misplaced_agreement"
    elif located and token == want:
        event = "recovery"
    else:
        event = "challenge" if exact else "other"
    out.update(comparable=int(eligible), agreement=int(match), shared_wrong=int(wrong),
               high_wrong=int(wrong and words[0]["score"] >= HIGH), ocr_exact=int(exact))
    out.update({k: int(k == event) for k in PARTS})
    return out


def consensus(ref, streams, token):
    # All streams have already been checked against the same original OCR rectangle.
    check(len(streams) == 3 and all([w["box"] for w in st] == [w["box"] for w in streams[0]]
                                  for st in streams), "Changed seed geometry")
    agreed = bool(token) and all(len(st) == 1 and st[0]["score"] >= HIGH
                                 and ev.nfc(st[0]["text"]) == token for st in streams)
    return Counter(n=1, unanimous=int(agreed),
                   unanimous_wrong=int(agreed and token != ref["words"][0]["text"]))


def contrast(stats, n=1536):
    """One source contributes six paired binary indicators in fixed order."""
    check(len(stats) == n and all(len(s) == 6 for s in stats.values()), "Incomplete paired observations")
    values = np.array([[[[pair[c][k] for k in EVENTS] for c in ("tight", "pad")] for pair in stats[g]]
                       for g in sorted(stats)], dtype=np.int64)
    check(values.shape == (n, 6, 2, 3) and values.min() >= 0 and values.max() <= 1, "Invalid indicator")
    diff = values[:, :, 1, :]-values[:, :, 0, :]
    net = diff.sum(axis=1)
    rng = np.random.Generator(np.random.PCG64(SEED))
    estimates = np.empty((DRAWS, len(EVENTS)), dtype=np.float64)
    for start in range(0, DRAWS, 100):
        take = rng.integers(n, size=(100, n))
        estimates[start:start+100] = net[take].sum(axis=1)*100/(n*6)
    limits = np.percentile(estimates, [2.5, 97.5], axis=0, method="linear")
    return {k: dict(tight=int(values[:, :, 0, j].sum()), pad=int(values[:, :, 1, j].sum()),
                    gained=int((diff[:, :, j] > 0).sum()), lost=int((diff[:, :, j] < 0).sum()),
                    delta=int(net[:, j].sum()), delta_pp=int(net[:, j].sum())*100/(6*n),
                    interval_pp=limits[:, j].tolist())
            for j, k in enumerate(EVENTS)}


def validate(result):
    shapes, methods, unanimous = (result[k] for k in ("shapes", "methods", "unanimous"))
    for crop in observer.VIEWS:
        check(len(shapes[crop]) == 33 and sum(shapes[crop][k]["n"] for k in
              (*old.SINGLE, "code", "bn", "en", "pair", "blank")) == observer.COUNT, "Shape inventory drift")
        for arm in old.ARMS:
            check(len(unanimous[crop][arm]) == 18, "Missing agreement scope")
            for key, bucket in methods[crop][arm].items():
                check(set(bucket) == set(shapes[crop]), "Missing method scope")
                scale = 3 if key == "pooled" else 1
                for scope, c in bucket.items():
                    control = "comparable" not in c
                    check(all(c[k] == shapes[crop][scope][k]*scale for k in ("n", "token", "outside")),
                          "Shape exposure drift")
                    if control:
                        continue
                    check(c["n"] == sum(c[k] for k in PARTS) == c["comparable"]+c["inconclusive"]
                          and c["agreement"] == sum(c[k] for k in PARTS[:3])
                          and c["located_wrong_agreement"] <= c["shared_wrong"] <= c["agreement"]
                          and c["high_wrong"] <= c["shared_wrong"] and c["joint_exact"] <= c["ocr_exact"]
                          and c["high_wrong"] >= scale*unanimous[crop][arm][scope]["unanimous_wrong"],
                          "Inconsistent comparisons")
    for event, block in result["secondary"].items():
        check(block["pad"]-block["tight"] == block["delta"] == block["gained"]-block["lost"]
              and all(block[k] == methods[k]["marks"]["pooled"]["amount"][event] for k in observer.VIEWS),
              "Paired comparison drift")


def score(refs, readings, observations):
    old._groups(refs)
    old._streams(readings, len(refs))
    shapes = {c: {} for c in observer.VIEWS}
    methods = {c: {a: {k: {} for k in ("pooled", *map(str, old.SEEDS))} for a in old.ARMS}
               for c in observer.VIEWS}
    unanimous = {c: {a: {} for a in old.ARMS} for c in observer.VIEWS}
    pairs, distinct = defaultdict(list), defaultdict(set)
    for i, (ref, row) in enumerate(zip(refs, observations, strict=True)):
        check(ref["id"] == row["id"], "Unbound observation")
        keys, group = list(scopes(ref)), ref["group"]
        for crop in observer.VIEWS:
            record(shapes[crop], keys, shape(ref, row["boxes"], row[crop]), group, distinct)
        for arm in old.ARMS:
            streams = []
            for seed in old.SEEDS:
                words = readings[arm][seed][i]
                check([w["box"] for w in words] == row["boxes"], "Different OCR and Reader extent")
                streams.append(words)
                pair = {}
                for crop in observer.VIEWS:
                    counts = pair[crop] = compare(ref, words, row[crop]["token"])
                    for key in ("pooled", str(seed)):
                        record(methods[crop][arm][key], keys, counts, group, distinct)
                if arm == "marks" and ref["view"] == "amount":
                    pairs[group].append(pair)
            if ref["view"] in old.SINGLE:
                for crop in observer.VIEWS:
                    counts = consensus(ref, streams, row[crop]["token"])
                    record(unanimous[crop][arm], keys, counts, group, distinct)
    arm, crop, view = PRIMARY
    c = methods[crop][arm]["pooled"][view]
    check(c["n"] == 9216, "Primary population drift")
    primary = dict(c, wrong_given_agreement=c["shared_wrong"]/c["agreement"] if c["agreement"] else None,
                   wrong_per_reading=c["shared_wrong"]/c["n"])
    report = dict(primary=primary, methods=methods, shapes=shapes, unanimous=unanimous,
                  secondary=contrast(pairs), bootstrap=dict(seed=SEED, draws=DRAWS, groups=1536))
    validate(report)
    return report
