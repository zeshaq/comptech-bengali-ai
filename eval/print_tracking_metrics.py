"""Score the frozen synthetic tracking development pack. No fitting or confidence policy.

score(root, pin, paths, ambiguity, *, pins=None) takes method -> integer
seed -> predictions.jsonl path. Optional pins mirror these maps under keys
'main' and 'ambiguity'. Verify model and execution receipts independently.
"""
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import print_tracking as panel
import printed_evidence as ev
from print_tracking_geometry import budget, required
from print_tracking import ink, check
import robust_ink

PACK = "7b8f90f59ddc62bbf21770ee732c0e00026582c756a6f3c69759485bdc05abee"
METHODS = ("original", "parent", "relative", "compact", "expanded")
SEEDS = (1217, 1218, 1219)
DRAWS = 2000
SYMBOLS = frozenset(panel.keys.vocab.ALPHABET) - {" "}
HIGH = Decimal(".99")


def matrix(data):
    check(type(data) is dict and data.keys() == set(METHODS) and all(
        type(arms) is dict and arms.keys() == set(SEEDS) and all(type(s) is int for s in arms)
        for arms in data.values()), "Expected five boundary methods and three reader seeds")


def files(paths, n, expected=None):
    matrix(paths)
    if expected is not None:
        matrix(expected)
    streams, receipt = {}, {}
    for method in METHODS:
        streams[method], receipt[method] = {}, {}
        for seed in SEEDS:
            path = Path(paths[method][seed])
            check(not path.is_symlink() and path.is_file(), "Missing prediction file")
            raw = path.read_bytes()
            pin = sha256(raw).hexdigest()
            check(expected is None or expected[method][seed] == pin, "Changed prediction digest")
            lines = raw.splitlines()
            check(len(lines) == n, "Incomplete or extra prediction rows")
            streams[method][seed] = lines
            receipt[method][seed] = pin
    return streams, receipt


def decode(raw, item):
    row = ev.parse(raw)
    check(type(row) is dict and row.keys() == ink.KEYS | {"words"}
          and all(type(row[k]) is type(v) and row[k] == v for k, v in item.items())
          and type(row["words"]) is list, "Prediction format or order changed")
    for w in row["words"]:
        check(ev.valid_word(w, item["width"], item["height"]) and set(w["text"]) <= SYMBOLS
              and required(w["text"]) <= budget(w["box"])[1], "Invalid region, text or CTC probability")
    return row["words"]


def partition(line, boxes):
    borders = {(a[2], b[0]) for a,b in zip(boxes, boxes[1:])}
    cuts = [g in borders for g in line.gaps]
    check(line.regions(cuts) == boxes, "Unreachable ink partition")
    return [g for g in line.gaps if g in borders]


def contacts(gold, boxes, delta):
    """Record positive area and changed reference pixels separately. Edges alone do not count."""
    area, inked = [], []
    for word in gold:
        l, t, r, b = word["box"]
        overlap, touched = set(), set()
        for j, (x,y,u,v) in enumerate(boxes):
            a, d, c, f = max(x,l), max(y,t), min(u,r), min(v,b)
            if a < c and d < f:
                overlap.add(j)
                if delta[d:f,a:c].any():
                    touched.add(j)
        area.append(overlap)
        inked.append(touched)
    return area, inked


def structure(ref, words, delta, selected):
    """All assignments and code ownership depend on geometry alone."""
    gold = ref["words"]
    boxes = [w["box"] for w in words]
    match = {i:j for j,i in ev.match(gold, words)}
    check(list(match) == sorted(match), "Reading order is inconsistent with the measured partition")
    centers = [a["box"][2]+b["box"][0] for a,b in zip(gold,gold[1:])]
    hits = sum(any(2*l <= m < 2*r for m in centers) for l,r in selected)
    c = Counter(bands=1, positive=int(bool(gold)), negatives=int(not gold), gold=len(gold),
                emitted=len(words), located=len(match), missed=len(gold)-len(match),
                extras=len(words)-len(match), no_mask=int(bool(gold) and not words),
                false_foreground=int(not gold and bool(words)), spaces=len(centers),
                selected=len(selected), correct_cuts=hits, false_cuts=len(selected)-hits,
                wide_emitted=sum(budget(b)[0] for b in boxes))
    if ref["kind"] != "target":
        return c, match
    area, inked = contacts(gold, boxes, delta)
    indices = [i for i,w in enumerate(gold) if w["text"].isdecimal()]
    check(indices in ([2],[2,3]), "Unexpected target layout")
    clean = all(i in match and inked[i] == {match[i]}
                and all(match[i] not in o for k,o in enumerate(inked) if k != i) for i in indices)
    other = set().union(*(o for i,o in enumerate(inked) if i not in indices))
    c.update(codes=len(indices), split_codes=sum(len(inked[i]) > 1 for i in indices),
             untouched_codes=sum(not inked[i] for i in indices),
             box_split_codes=sum(len(area[i]) > 1 for i in indices),
             code_flank_crossing=int(any(inked[i] & other for i in indices)),
             wide_codes=sum(budget(gold[i]["box"])[0] for i in indices),
             wide_located_codes=sum(i in match and budget(boxes[match[i]])[0] for i in indices))
    if len(indices) == 1:
        c.update(singles=1, single_isolated=int(clean), single_split=int(len(inked[2]) > 1))
    else:
        c.update(pairs=1, pair_separate=int(clean), joined=int(bool(inked[2] & inked[3])),
                 box_joined=int(bool(area[2] & area[3])), pair_split=int(any(len(inked[i]) > 1 for i in indices)),
                 central_cut=int(any(2*l <= centers[2] < 2*r for l,r in selected)))
    return c, match


def reading(ref, words, structure_result):
    shape, match = structure_result
    c, gold = shape.copy(), ref["words"]
    reverse = {j:i for i,j in match.items()}
    exact, codes = [], []
    for i, word in enumerate(gold):
        want = word["text"]
        raw = words[match[i]]["text"] if i in match else ""
        got = ev.nfc(raw)
        same = want == got
        exact.append(same)
        c.update(correct=int(same), literal=int(want == raw), wrong_matched=int(i in match and not same))
        if want.isdecimal():
            codes.append(same)
            value = got.isdecimal() and ev.values(got) == ev.values(want)
            lead = int(want[0]) == 0
            c.update(code_exact=int(same), code_value=int(value), script_only=int(value and not same),
                     leading=int(lead), leading_correct=int(lead and same),
                     dropped_zero=int(lead and got.isdecimal() and ev.values(got) == ev.values(want[1:])),
                     nondigit_output=int(bool(got) and not got.isdecimal()))
        else:
            script = ev.script(want)
            c[script+"_gold"] += 1
            c[script+"_correct"] += int(same)
            c[script+"_digit_intrusion"] += int(bool(ev.digits(got)))
    for j, w in enumerate(words):
        correct = j in reverse and exact[reverse[j]]
        high = w["score"] >= HIGH
        c.update(high=int(high), high_wrong=int(high and not correct), empty_text=int(not w["text"]),
                 extra_digit_regions=int(j not in reverse and bool(ev.digits(w["text"]))))
    c.update(complete=int(all(exact) and not c["extras"]), all_gold=int(all(exact)),
             positive_exact=int(bool(gold) and all(exact) and not c["extras"]),
             blank_correct=int(not gold and not words),
             blank_text=int(not gold and any(w["text"] for w in words)),
             blank_regions=len(words) if not gold else 0,
             empty_positive=int(bool(gold) and not any(w["text"] for w in words)))
    if codes:
        c.update(code_hits=int(all(codes)),
                 single_exact=int(c["single_isolated"] and all(codes)),
                 pair_exact=int(c["pair_separate"] and all(codes)))
    return c, exact


def ambiguous(ref, words, delta, selected):
    one, two = [structure(dict(ref, **alt), words, delta, selected)[0] for alt in ref["alternatives"]]
    first, second = one["single_isolated"], two["pair_separate"]
    check(first+second <= 1, "Conflicting layout classification")
    return Counter(rasters=1, fits_one=first, fits_two=second, neither=1-first-second,
                   no_mask=two["no_mask"], joined=two["joined"], box_joined=two["box_joined"])


def compare(ref, prior, treatment, before, after):
    """Paired changes preserve identity even for two identical strings."""
    a, old = prior
    b, new = treatment
    c = Counter(gold=len(old), retained=sum(x and y for x,y in zip(old,new)),
                complete_gain=int(b["complete"] > a["complete"]), complete_loss=int(b["complete"] < a["complete"]))
    for w, x, y in zip(ref["words"],old,new,strict=True):
        name = "code" if w["text"].isdecimal() else ev.script(w["text"])
        c.update(gained=int(y and not x), lost=int(x and not y))
        c[name+"_gained"] += int(y and not x)
        c[name+"_lost"] += int(x and not y)
    old_boxes = {tuple(w["box"]):w for w in before}
    for w in after:
        previous = old_boxes.get(tuple(w["box"]))
        if previous:
            c.update(same_box=1, changed_text=int(previous["text"] != w["text"]),
                     changed_score=int(previous["score"] != w["score"]))
    if a["pairs"]:
        c.update(new_join=int(b["joined"] and not a["joined"]), resolved_join=int(a["joined"] and not b["joined"]),
                 separate_to_join=int(a["pair_separate"] and b["joined"]),
                 exact_pair_to_join=int(a["pair_exact"] and b["joined"]),
                 pair_loss=int(a["pair_exact"] and not b["pair_exact"]),
                 pair_gain=int(b["pair_exact"] and not a["pair_exact"]))
    if a["singles"]:
        c.update(new_split=int(b["single_split"] and not a["single_split"]),
                 resolved_split=int(a["single_split"] and not b["single_split"]),
                 single_gain=int(b["single_exact"] and not a["single_exact"]),
                 single_loss=int(a["single_exact"] and not b["single_exact"]))
    return c


def scopes(ref):
    yield "unique", 1
    yield "placed", 1 if ref["kind"] == "target" else 4
    if ref["kind"] == "target":
        for name in ("target", ref["view"], ref["view"].split("_")[-1],
                     "script/"+ref["script"], "target/"+ref["paper"]):
            yield name, 1
    elif ref["blank"]:
        yield "negative", 1
        yield "negative/"+ref["paper"], 1
    else:
        yield "ordinary", 1
        yield "ordinary/"+ref["kind"], 1


def add(table, buckets, values):
    for name, weight in buckets:
        table[name].update(values if weight == 1 else {k:v*weight for k,v in values.items()})


def group_pages(root, refs):
    index = {ref["id"]:ref for ref in refs}
    pages = []
    seen = Counter()
    for raw in (root/"pages.jsonl").read_bytes().splitlines():
        page = json.loads(raw)
        path = root/"pages"/page["img"]
        check(not path.is_symlink() and ink.digest(path) == page["id"], "Changed composite")
        ids, y = [], 0
        for line in page["lines"]:
            r = index[line["id"]]
            lifted = [dict(text=w["text"],box=[a,t+y,b,u+y]) for w in r["words"] for a,t,b,u in [w["box"]]]
            check(r["group"] == page["group"] and r["view"] in ("ordinary", page["view"])
                  and line["crop"] == [0,y,page["width"],y+r["height"]] and r["width"] == page["width"]
                  and lifted == line["words"], "Invalid placement or order")
            y += r["height"]
            ids.append(r["id"])
        check(len(set(ids)) == len(ids) == 5 and y == page["height"], "Incomplete page")
        seen.update(ids)
        pages.append((page["group"], ids))
    check(len(pages) == 1024 and all(seen[k] == (1 if r["kind"] == "target" else 4)
                                     for k,r in index.items()), "Unexpected placement count")
    return pages


def observations(root, ref, sources, streams, i):
    """Validate crop pixels and reconstruct both foreground paths once per input."""
    item = {k:ref[k] for k in ink.KEYS}
    pixels = ink.load_image(root/"inputs", item)
    paper, _ = panel.canvas(sources[ref["group"]], ref["kind"])
    delta = pixels != np.asarray(paper)
    masks = {False:ink.Line.observe(pixels), True:robust_ink.RobustLine.observe(pixels)}
    rows = {}
    for m in METHODS:
        words = {s:decode(streams[m][s][i], item) for s in SEEDS}
        boxes = [w["box"] for w in words[SEEDS[0]]]
        check(all([w["box"] for w in words[s]] == boxes for s in SEEDS), "Changed boxes across readers")
        line = masks[m != "original"]
        cuts = partition(line, boxes)
        if "alternatives" in ref:
            rows[m] = ambiguous(ref, words[SEEDS[0]], delta, cuts)
        else:
            shape = structure(ref,words[SEEDS[0]],delta,cuts)
            shape[0].update(candidates=len(line.gaps), no_gap_ink=int(bool(line.extent) and not line.gaps))
            rows[m] = {s:(reading(ref,words[s],shape),words[s]) for s in SEEDS}
    return rows


RATES = {
    "placed": ("placed","correct","gold"),
    "unique": ("unique","correct","gold"),
    "ordinary": ("ordinary","correct","gold"),
    "target": ("target","correct","gold"),
    "single_exact": ("target","single_exact","singles"),
    "single_split": ("target","single_split","singles"),
    "pair_exact": ("target","pair_exact","pairs"),
    "pair_separate": ("target","pair_separate","pairs"),
    "pair_joined": ("target","joined","pairs"),
    "code_exact": ("target","code_exact","codes"),
    "code_value": ("target","code_value","codes"),
    "leading": ("target","leading_correct","leading"),
    "pages": ("pages","exact","pages"),
    **{s:("script/"+s,"code_exact","codes") for s in panel.keys.SCRIPTS},
}


def intervals(groups):
    """Joint draws resample whole sources. Within each draw pool counts across seeds."""
    keys = sorted(groups)
    rng = np.random.Generator(np.random.PCG64(5201))
    draws = rng.integers(0,len(keys),(DRAWS,len(keys)))
    weights = np.array([np.bincount(d,minlength=len(keys)) for d in draws])
    paired = {m:{} for m in METHODS[:-1]}
    for name, (scope, hit, total) in RATES.items():
        data = np.array([[groups[g][m][scope][hit] for m in METHODS] +
                         [groups[g]["expanded"][scope][total]] for g in keys], dtype=np.int64)
        check(all(groups[g][m][scope][total] == data[i,-1] for i,g in enumerate(keys)
                  for m in METHODS), "Unpaired rate denominator")
        sums = data.sum(axis=0)
        samples = weights @ data
        check(sums[-1] > 0 and (samples[:,-1] > 0).all(), "Empty rate denominator")
        for j, m in enumerate(METHODS[:-1]):
            change = data[:,-2]-data[:,j]
            draw = 100*(samples[:,-2]-samples[:,j])/samples[:,-1]
            low, high = np.percentile(draw,[2.5,97.5])
            paired[m][name] = dict(n=int(sums[-1]), baseline=int(sums[j]), expanded=int(sums[-2]),
                delta_pp=float(100*(sums[-2]-sums[j])/sums[-1]), interval_pp=[float(low),float(high)],
                group_up=int((change>0).sum()), group_down=int((change<0).sum()),
                group_unchanged=int((change==0).sum()))
    return paired


def tables(names):
    return {m:{s:defaultdict(Counter) for s in SEEDS} for m in names}


def pooled(seeds):
    sums = defaultdict(Counter)
    for scopes in seeds.values():
        for name, counts in scopes.items():
            sums[name].update(counts)
    return dict(pooled=dict(sums), seeds={k:dict(v) for k,v in seeds.items()})


def score(root, pin, paths, ambiguity, *, pins=None, sensitivity=None):
    """Return only aggregate metrics, paired changes and the digests of inputs scored."""
    root = Path(root)
    check(pin == PACK, "Expected frozen development stage")
    info, refs = panel.load(root, pin)
    check(info["split"] == "dev" and len(refs) == 2048 and (pins is None or
          type(pins) is dict and pins.keys() == {"main","ambiguity"}), "Invalid study or prediction pins")
    if pins is not None:
        for expected in pins.values():
            matrix(expected)
    for file in (ink.__file__, panel.__file__, panel.keys.__file__):
        check(ink.digest(Path(file)) == info["scripts"][Path(file).name], "Changed rendering or partition code")
    sources = {s["group"]:s for s in map(json.loads,(root/"sources.jsonl").read_bytes().splitlines())}
    pages = group_pages(root,refs)
    control = root/"ambiguity"
    rows = [json.loads(line) for line in (control/"manifest.jsonl").read_bytes().splitlines()]
    items = ink.manifest(control/"inputs",info["files"]["ambiguity/inputs/manifest.jsonl"])
    check(len(rows) == len(items) == 32 and all({k:r[k] for k in ink.KEYS} == item
          for r,item in zip(rows, items)), "Wrong ambiguity set")
    first, proof = files(paths,len(refs), None if pins is None else pins["main"])
    second, alt_proof = files(ambiguity,len(rows), None if pins is None else pins["ambiguity"])
    ambiguous_counts = {m:Counter() for m in METHODS}
    retained = {m:Counter() for m in METHODS}
    for i,ref in enumerate(rows):
        for m,c in observations(control,ref,sources,second,i).items():
            ambiguous_counts[m].update(c)
            if sensitivity is not None and ref["group"] not in sensitivity:
                retained[m].update(c)
    totals, changes = tables(METHODS), tables(METHODS[:-1])
    groups = defaultdict(lambda:{m:defaultdict(Counter) for m in METHODS})
    flags = {}
    for i,ref in enumerate(refs):
        current = observations(root,ref,sources,first,i)
        buckets = tuple(scopes(ref))
        flags[ref["id"]] = {}
        for s in SEEDS:
            treatment, after = current["expanded"][s]
            for m in METHODS:
                measurement, before = current[m][s]
                counts, _ = measurement
                add(totals[m][s],buckets,counts)
                add(groups[ref["group"]][m],buckets,counts)
                flags[ref["id"]][s,m] = (counts["complete"], counts["all_gold"])
                if m != "expanded":
                    add(changes[m][s],buckets,compare(ref,measurement,treatment,before,after))
    check(len(groups) == 256, "Incomplete source coverage")
    for group, ids in pages:
        for s in SEEDS:
            correct = all(flags[k][s,"expanded"][0] for k in ids)
            for m in METHODS:
                ok = all(flags[k][s,m][0] for k in ids)
                c = dict(pages=1, exact=int(ok), all_gold=int(all(flags[k][s,m][1] for k in ids)))
                totals[m][s]["pages"].update(c)
                groups[group][m]["pages"].update(c)
                if m != "expanded":
                    changes[m][s]["pages"].update(gained=int(correct and not ok), lost=int(ok and not correct))
    for m in METHODS:
        for s in SEEDS:
            p = totals[m][s]["placed"]
            check(p["gold"] == 14848 and p["bands"] == 5120 and p["correct"]+p["wrong_matched"]+p["missed"]
                  == p["gold"] and p["extras"]+p["located"] == p["emitted"], "Unbalanced counts")
    estimates = intervals(groups)
    report = dict(stage_sha256=pin, predictions_sha256=dict(main=proof, ambiguity=alt_proof),
                  sources=len(groups), draws=DRAWS,
                  methods={m:dict(pooled(totals[m]), ambiguity=ambiguous_counts[m]) for m in METHODS},
                  paired={"expanded-"+m:dict(pooled(changes[m]), estimates=estimates[m]) for m in METHODS[:-1]})
    if sensitivity is not None:
        check(len(sensitivity) == 13 and set(sensitivity) <= set(sources)
              and all(c["rasters"] == 30 for c in retained.values()), "Unexpected exclusions")
        subset = {k:v for k,v in groups.items() if k not in sensitivity}
        check(len(subset) == 245, "Wrong number of paired sources")
        report["sensitivity"] = dict(sources=len(subset), ambiguity=retained,
                                     paired={"expanded-"+m:v for m,v in intervals(subset).items()})
    return report
