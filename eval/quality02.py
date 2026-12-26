"""Development-only book-disjoint reader calibration and routing replay."""
import argparse
from bisect import bisect_right
from collections import Counter
from difflib import SequenceMatcher
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from statistics import mean
import os

from PIL import Image, ImageChops, ImageStat
from . import hybrid01 as archive, real114_text as rt, selector01


def require(ok):
    if not ok:
        raise ValueError("Invalid or incompatible development evidence")


def edge(image):
    w, h = image.size
    require(image.mode == "L" and w >= 2 and h > 0)
    diff = ImageChops.difference(image.crop((1,0,w,h)), image.crop((0,0,w-1,h)))
    return ImageStat.Stat(diff).rms[0]


def fit(samples, cuts):
    hits, counts = Counter(), Counter()
    for value, good in samples:
        b = bisect_right(cuts, value)
        counts[b] += 1
        hits[b] += good
    return [(hits[b]+1)/(counts[b]+2) for b in range(len(cuts)+1)]


def metrics(samples):
    diff = Counter()
    for prob, good in samples:
        require(0 <= prob <= 1 and good in (0, 1))
        diff[min(9, int(10*prob))] += prob-good
    return dict(n=len(samples), hits=sum(g for _,g in samples),
                brier=mean((p-g)**2 for p,g in samples),
                ece=sum(abs(x) for x in diff.values())/len(samples))


def labels(lines, readings):
    ref, got = archive.flat(lines), archive.flat(readings)
    hits = [False]*len(got)
    for _, start, size in SequenceMatcher(None, ref, got, autojunk=False).get_matching_blocks():
        hits[start:start+size] = [True]*size
    rows, offset = [], 0
    for text in readings:
        tokens = rt.tokens(text)
        rows.append([hits[offset+j] for j,t in enumerate(tokens) if rt.kind(t) == "word"])
        offset += len(tokens)
    expected = rt.page(lines, readings)
    require(sum(map(sum, rows)) == expected["words_read"] and
            sum(map(len, rows)) == expected["words_read"] + expected["extra_words"])
    return rows


def check_split(left, right):
    require(left and right)
    require({p["book"] for p in left}.isdisjoint(p["book"] for p in right))
    require({i for p in left for i in p["ids"]}.isdisjoint(i for p in right for i in p["ids"]))


def load(root):
    _, jobs = archive.archive(root)
    ledger = archive.source.scored(archive.source.load(root/"real114/dev-stage-repro/ledger.jsonl"))
    frozen = archive.source.load(root/"real114/dev/runs/syllable-27/observations.jsonl")
    scores = {r["id"]: [w["score"] for w in r["words"]] for r in frozen}
    pages = []
    for p, (lines, readers) in zip(ledger, jobs, strict=True):
        ids = [b["id"] for b in p["bands"]]
        quality, native = [], []
        for key in ids:
            blob = (root/"real118/inputs"/(key+".png")).read_bytes()
            require(sha256(blob).hexdigest() == key)
            with Image.open(BytesIO(blob)) as image:
                quality.append(edge(image))
            require(all(0 <= x <= 1 for x in scores[key]))
            native.append(mean(scores[key]) if scores[key] else 0)
        pages.append(dict(ids=ids, book=p["book"], quality=quality, native=native,
                          lines=lines, readers=readers))
    books = sorted({p["book"] for p in pages}, key=lambda x: sha256(x.encode()).digest())
    train = [p for p in pages if p["book"] in books[:3]]
    diagnostic = [p for p in pages if p["book"] in books[3:]]
    require((len(books), len(train), len(diagnostic)) == (6,31,60))
    check_split(train, diagnostic)
    return train, diagnostic


def observations(pages, reader, feature):
    rows = []
    for p in pages:
        truth = labels(p["lines"], p["readers"][reader])
        for value, outcomes in zip(p[feature], truth, strict=True):
            rows.extend((value, hit) for hit in outcomes)
    return rows


def select(mode, keys, values):
    if mode == "primary":
        return set()
    if mode == "always":
        return set(range(len(keys)))
    require(mode in ("quality", "hash"))
    rank = values if mode == "quality" else [sha256(k.encode()).digest() for k in keys]
    return set(sorted(range(len(keys)), key=lambda i: (rank[i], keys[i]))[:len(keys)//5])


def swap(text, alt, main_prob, alt_prob):
    return (alt_prob > main_prob and selector01.plausible(alt)
            and not selector01.numbers(text) and not selector01.numbers(alt))


def predict(model, value):
    return model["values"][bisect_right(model["cuts"], value)]


def replay(pages, models, mode):
    totals = Counter(pages=len(pages), changes=0, conflicts=0)
    for p in pages:
        output = list(p["readers"]["muse"])
        selected = select(mode, p["ids"], p["quality"])
        totals.update(calls=len(output)+len(selected), crops=len(output))
        for i in selected:
            text, alt = output[i], p["readers"]["syllable-27"][i]
            if selector01.numbers(text) != selector01.numbers(alt):
                totals["conflicts"] += 1
            if swap(text, alt, predict(models["muse_quality"], p["quality"][i]),
                    predict(models["syllable-27_native"], p["native"][i])):
                totals["changes"] += int(text != alt)
                output[i] = alt
        totals.update(rt.page(p["lines"], output))
    return totals


def run(root, out):
    out.mkdir(mode=0o700)
    train, diagnostic = load(root)
    edges = sorted(v for p in train for v in p["quality"])
    bins = [edges[len(edges)*i//5] for i in range(1,5)]
    models, report = {}, {}
    for reader, feature in (("muse","quality"), ("syllable-27","quality"), ("syllable-27","native")):
        name = reader + "_" + feature
        cuts = bins if feature == "quality" else [.2,.4,.6,.8]
        samples = observations(train, reader, feature)
        models[name] = dict(cuts=cuts, values=fit(samples, cuts), constant=fit(samples, [])[0])
    (out/"fit.json").write_text(json.dumps(models, sort_keys=True))
    for name, model in models.items():
        reader, feature = name.split("_")
        samples = observations(diagnostic, reader, feature)
        report[name] = dict(constant=metrics([(model["constant"], y) for x,y in samples]),
                            calibrated=metrics([(predict(model, x), y) for x,y in samples]))
        if feature == "native":
            report[name]["raw"] = metrics(samples)
    routes = {mode:replay(diagnostic, models, mode) for mode in ("primary","quality","hash","always")}
    result = dict(calibration=report, routes=routes, fit_pages=len(train),
                  fit_crops=len(edges), diagnostic_pages=len(diagnostic))
    temp = out/"pending"
    temp.write_text(json.dumps(result, sort_keys=True, allow_nan=False))
    temp.rename(out/"summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.out)
