"""Reconcile archived development readings before a reference-assisted diagnostic."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from . import real118 as source, real114_text as rt

NAMES = ("muse", "syllable-27", "base", "v1")
PINS = {
    "real114/dev-stage-repro/ledger.jsonl": "95d3a09126985f5e4e0a19f9be605a5d872ffb6d8c8102c9b3d08173b7d28f12",
    "real118/inputs/manifest.jsonl": "f4c5d3137977ffd5dbfbc5ac4ea944f9672746f2a5dbbf4764935b4b903a2319",
    "real118/score.json": "6f22d60c5792785be3e0a70a8b4dfeba039f22a50f1d5322ce1dfd0ad6cce8a2",
    "real119/score.json": "efade68b4fc5decf0c9b028bd7c43124156e0070b39affb08219e6d367ba987f",
    "real119/real.jsonl": "ce7e6214b6c940bca2ed53405d80bc33a411e22bf968f6cf7a9c620a9c4d1c35",
    "real114/dev/runs/syllable-27/observations.jsonl": "132022f47a86bec36520ad7d2596d3996e859f39dfd92cd0a7fd39337338de67",
    "real118/runs/base/artifacts/run/predictions.jsonl": "8871868ee3cb5db5e33cb7cbb4e17c5bae2cdae4cce688219c54c84faa42676c",
    "real118/runs/v1/artifacts/run/predictions.jsonl": "4a9ebe4663b0c8da37620dd7ba97017ff5e1d38c4fa8a095f2fbf86541b6f63f",
}


def order(expected, actual):
    if actual != expected or len(set(actual)) != len(actual):
        raise ValueError("crop order or coverage changed")


def flat(lines):
    return [t for line in lines for t in rt.tokens(line)]


def choose(lines, primary, alternate):
    # Each prefix stores best weighted LCS and a bit per whole crop.
    ref = flat(lines)
    unit = len(ref) + 1
    weights = [dict(word=unit, number=1, mark=0)[rt.kind(t)] for t in ref]
    best = [(0, 0)] * unit
    for i, pair in enumerate(zip(primary, alternate, strict=True)):
        branches = []
        for side, text in enumerate(pair):
            row = [(score, path - (side << i)) for score, path in best]
            for token in rt.tokens(text):
                diagonal = row[0]
                for j, target in enumerate(ref, 1):
                    old = row[j]
                    value = max(old, row[j-1])
                    if token == target:
                        value = max(value, (diagonal[0] + weights[j-1], diagonal[1]))
                    row[j], diagonal = value, old
            branches.append(row)
        best = [a if a[0] >= b[0] else b for a, b in zip(*branches)]
    score, path = best[-1]
    return score // unit, [pair[(-path >> i) & 1] for i, pair in enumerate(zip(primary, alternate))]


def archive(root):
    for module, digest in ((source, "11b3691f263e9b7e0d76d513a17c7f8c731daeed0eea347ad51254f7ccfe18d7"),
                           (rt, "31bc7da34ea6260cfb83e0f5bc78f3ea61a0a12498809672c87ba4ca601929b7")):
        if sha256(Path(module.__file__).read_bytes()).hexdigest() != digest:
            raise ValueError("scorer changed")
    for name, digest in PINS.items():
        if sha256((root/name).read_bytes()).hexdigest() != digest:
            raise ValueError("archive pin mismatch: " + name)
    ledger, manifest, first, second, *files = [root/name for name in PINS]
    pages = source.scored(source.load(ledger))
    ids = [r["id"] for r in source.load(manifest)]
    order(sorted(b["id"] for p in pages for b in p["bands"]), ids)
    if (len(pages), len(ids), len({p["book"] for p in pages})) != (91, 2459, 6):
        raise ValueError("wrong development split")
    readers = dict(zip(NAMES, map(source.texts, files), strict=True))
    wanted = set(ids)
    for n, readings in readers.items():
        order(ids, [k for k in readings if k in wanted] if n == source.FROZEN else list(readings))
    # Decode only the development records named by the pinned ledger.
    index = (root/"real114/index.json").read_text()
    jobs = []
    books = {n: {} for n in readers}
    totals = {n: Counter() for n in readers}
    for page in pages:
        key = json.dumps({"id": page["id"], "book": page["book"], "split": "dev"},
                         ensure_ascii=False)[:-1] + ","
        if index.count(key) != 1:
            raise ValueError("missing or duplicate development reference")
        record, _ = json.JSONDecoder().raw_decode(index, index.index(key))
        lines = record["lines"]
        crops = {n: [r[b["id"]] for b in page["bands"]] for n, r in readers.items()}
        for n, text in crops.items():
            score = rt.page(lines, text)
            totals[n].update(score)
            books[n].setdefault(page["book"], Counter()).update(score)
        jobs.append((lines, crops))
    for path, names in ((first, NAMES[1:]), (second, NAMES)):
        expected = json.loads(path.read_text())
        for n in names:
            if dict(totals[n]) != expected["totals"][n] or books[n] != expected["books"][n]:
                raise ValueError("score drift: " + n)
            if (totals[n]["words"], totals[n]["numbers"]) != (20206, 298):
                raise ValueError("denominator drift")
    return totals, jobs


def compare(root):
    totals, jobs = archive(root)
    pairs = {"-".join(pair): Counter() for pair in combinations(NAMES, 2)}
    unique = {n: Counter() for n in NAMES}
    for lines, crops in jobs:
        tokens = flat(lines)
        hits = {n: rt.matched(tokens, flat(text))[0] for n, text in crops.items()}
        for i, token in enumerate(tokens):
            kind = rt.kind(token)
            if kind == "mark":
                continue
            correct = [n for n in NAMES if hits[n][i]]
            if len(correct) == 1:
                unique[correct[0]][kind] += 1
            for a, b in combinations(NAMES, 2):
                result = ("both_miss", "rescue", "loss", "both_hit")[2*hits[a][i]+hits[b][i]]
                pairs[a+"-"+b][kind+"_"+result] += 1
        for a, b in combinations(NAMES, 2):
            limit, choice = choose(lines, crops[a], crops[b])
            score = rt.page(lines, choice)
            singles = [sum(h and rt.kind(t) == "word" for t, h in zip(tokens, hits[n]))
                       for n in (a, b)]
            if max(score["words_read"], *singles) > limit:
                raise ValueError("invalid ceiling")
            pairs[a+"-"+b].update(score, ceiling=limit)
    return dict(totals=totals, unique=unique, pairs=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = compare(args.root)
    with args.output.open("x") as stream:
        json.dump(result, stream, sort_keys=True)
