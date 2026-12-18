"""CPU-only scorer for the frozen study 59 development panel.

score(root, pin, paths, *, pins) requires {method: {integer seed: path}}
and a matching map of verified prediction SHA-256 strings. The caller checks
the fit and observation receipts. No model, fitting data or network needed.
Geometry counts each band once, reading tables once per seed. Page and placed
counts include the exact number of reuses in the maps. All results aggregate.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import print_tracking_metrics as m
import print_spacing59 as panel

PACK = "624115b54bbff364f408ff40fedc85d6bee69cd949b91568192346b84233e748"
ARMS = ("expanded", "control", "varied")
SEEDS = m.SEEDS
DRAWS = 2000
check, ink, ev = m.check, m.ink, m.ev


def files(paths, pins, n):
    streams, proof = {}, {}
    for data in (paths, pins):
        check(type(data) is dict and data.keys() == set(ARMS) and all(type(mapping) is dict
              and mapping.keys() == set(SEEDS) and all(type(s) is int for s in mapping)
              for mapping in data.values()), "Expected three methods and three integer reader seeds")
    for arm in ARMS:
        streams[arm], proof[arm] = {}, {}
        for s in SEEDS:
            path = Path(paths[arm][s])
            check(not path.is_symlink() and path.is_file(), "Missing prediction file")
            raw = path.read_bytes()
            digest = sha256(raw).hexdigest()
            rows = raw.splitlines()
            check(digest == pins[arm][s] and len(rows) == n, "Digest or prediction count changed")
            streams[arm][s], proof[arm][s] = rows, digest
    return streams, proof


def load(root, pin):
    path = root/"summary.json"
    check(pin == PACK and not root.is_symlink() and not path.is_symlink() and ink.digest(path) == PACK,
          "Expected the complete study 59 development panel")
    info = json.loads(path.read_bytes())
    check(info["version"] == panel.k.VERSION and info["split"] == "dev", "Different protocol")
    for name, digest in info["files"].items():
        p = root/name
        check(not p.is_symlink() and ink.digest(p) == digest, "Changed input evidence")
    for module in (panel, ink, m.robust_ink):
        script = Path(module.__file__)
        check(ink.digest(script) == info["scripts"][script.name], "Changed rendering or foreground")
    items = ink.manifest(root/"inputs", info["inputs_sha256"])
    refs = list(map(json.loads, (root/"manifest.jsonl").read_bytes().splitlines()))
    groups, pages = defaultdict(list), defaultdict(list)
    for i, (ref, item) in enumerate(zip(refs, items, strict=True)):
        check({k: ref[k] for k in ink.KEYS} == item, "Changed reference alignment")
        groups[ref["group"]].append((i, ref, item))
    for p in map(json.loads, (root/"pages.jsonl").read_bytes().splitlines()):
        pages[p["group"]].append(p)
    check(len(refs) == 5376 and len(groups) == len(pages) == 256 and groups.keys() == pages.keys()
          and all(len(g) == 21 for g in groups.values()), "Incomplete group assignments")
    return groups, pages


def line_scopes(ref):
    kind, view = ref["kind"], ref["view"]
    yield "unique", 1
    yield "placed", 16 if ref["blank"] else 4
    if kind == "target":
        for name in ("target", "target/"+view, "target/script/"+ref["script"],
                     "target/slot/"+str(ref["code_indices"][0])):
            yield name, 1
    elif kind == "negative":
        yield "negative", 1
        yield "negative/"+ref["paper"], 1
    else:
        for name in ("ordinary", "ordinary/"+kind, "spacing/"+view, "ordinary/"+kind+"/"+view,
                     "face/"+ref["face"], "paper/"+ref["paper"], "ordinary/"+kind+"/face/"+ref["face"]):
            yield name, 1
        if kind == "amount":
            number = next(w["text"] for w, role in zip(ref["words"], ref["roles"], strict=True)
                          if role in ("number", "price"))
            yield "ordinary/amount/"+("ascii" if ev.digits(number).isascii() else "bengali"), 1


def word_scopes(ref, i):
    role = ref["roles"][i]
    yield "role/"+role, 1
    if ref["kind"] == "target":
        yield "target/role/"+role, 1
    else:
        yield "ordinary/role/"+role, 1
        yield "spacing/"+ref["view"]+"/role/"+role, 1
    if role in ("number", "price", "stock"):
        yield "ordinary/numeric", 1
    if role in ("number", "price"):
        digits = ev.digits(ref["words"][i]["text"])
        check(digits and (digits.isascii() or all(ord(c) in range(0x9e6, 0x9f0) for c in digits)),
              "Mixed script in ordinary amount")
        script = "ascii" if digits.isascii() else "bengali"
        yield "amount/"+script, 1
        yield "amount/"+script+"/"+role, 1


def geometry(ref, words, delta, gaps, cuts):
    """Text-free IoU assignment, cut locations and actual ink contacts.

    Every role owns left and right boundaries separately. Sum either side to
    count each true space once. A loose match may survive a split or join.
    """
    gold = ref["words"]
    # Use the generic matcher only. Study 52's special code slot was fixed.
    c, match = m.structure(dict(kind="band", words=gold), words, delta, cuts)
    centers = [a["box"][2]+b["box"][0] for a, b in zip(gold, gold[1:])]
    hit = [any(2*a <= x < 2*b for a, b in cuts) for x in centers]
    exact = len(match) == len(gold) == len(words) and all(hit) and len(cuts) == len(hit)
    c.update(candidates=len(gaps), missed_cuts=len(hit)-sum(hit), partition_exact=int(exact))
    _, contacts = m.contacts(gold, [w["box"] for w in words], delta)
    counts = []
    for i, word in enumerate(gold):
        neighbors = set().union(*(a for j, a in enumerate(contacts) if j != i))
        clean = i in match and contacts[i] == {match[i]} and match[i] not in neighbors
        l, _, r, _ = word["box"]
        interior = [g for g in gaps if l < g[0] < g[1] < r]
        counts.append(Counter(gold=1, located=int(i in match), isolated=int(clean),
                              wide_ref=int(m.budget(word["box"])[0]),
                              wide_match=int(i in match and m.budget(words[match[i]]["box"])[0]),
                              split=int(len(contacts[i]) > 1), joined=int(bool(contacts[i] & neighbors)),
                              untouched=int(not contacts[i]), interior=len(interior),
                              false_cuts=sum(g in cuts for g in interior),
                              left=int(i > 0), left_missed=int(i > 0 and not hit[i-1]),
                              right=int(i < len(hit)), right_missed=int(i < len(hit) and not hit[i])))
    c["unassigned_false_cuts"] = c["false_cuts"] - sum(v["false_cuts"] for v in counts)
    idx = ref["code_indices"]
    if idx:
        check(len(idx) in (1, 2) and idx == list(range(idx[0], idx[0]+len(idx))) and
              idx == [i for i, r in enumerate(ref["roles"]) if r == "code"], "Wrong code positions")
        others = set().union(*(a for j, a in enumerate(contacts) if j not in idx))
        c.update(codes=len(idx), code_flank_crossing=int(any(others & contacts[i] for i in idx)))
        if len(idx) == 1:
            c.update(singles=1, single_isolated=counts[idx[0]]["isolated"], single_split=counts[idx[0]]["split"])
        else:
            a, b = idx
            c.update(pairs=1, pair_separate=int(all(counts[i]["isolated"] for i in idx)),
                     pair_split=int(any(counts[i]["split"] for i in idx)),
                     joined=int(bool(contacts[a] & contacts[b])), central_cut=int(hit[a]))
    return c, counts, match


def reading(ref, words, shape):
    """Literal and NFC correctness with the same text-free assignment for every seed."""
    geom, terms, match = shape
    counts = Counter(bands=1, emitted=len(words), extras=geom["extras"])
    details, correct = [], set()
    for i, w in enumerate(ref["words"]):
        want = w["text"]
        raw = words[match[i]]["text"] if i in match else ""
        got = ev.nfc(raw)
        same = got == want
        if same:
            correct.add(match[i])
        isolated = terms[i]["isolated"]
        c = Counter(gold=1, correct=int(same), literal=int(raw == want), missed=int(i not in match),
                    wrong_matched=int(i in match and not same), isolated=isolated,
                    isolated_correct=int(same and isolated), isolated_wrong=int(not same and isolated),
                    wide_ref=terms[i]["wide_ref"], wide_match=terms[i]["wide_match"],
                    wide_ref_correct=int(same and terms[i]["wide_ref"]),
                    wide_match_correct=int(same and terms[i]["wide_match"]))
        c.update(ev.digit_counts(want, got))
        if ev.digits(want):
            table = panel.t.cw.TO_ASCII
            # This stricter measure preserves punctuation and non-digit letters.
            c["script_only"] = int(not same and want.translate(table) == got.translate(table))
        details.append(c)
        counts.update(c)
    for j, word in enumerate(words):
        high = word["score"] >= m.HIGH
        counts.update(empty_text=int(not word["text"]), high=int(high), high_wrong=int(high and j not in correct))
    complete = len(correct) == len(ref["words"]) == len(words)
    blank = ref["blank"]
    counts.update(complete=int(complete), all_gold=int(len(correct) == len(ref["words"])),
                  negative=int(blank), blank_correct=int(blank and not words),
                  blank_regions=len(words) if blank else 0,
                  blank_text=int(blank and any(w["text"] for w in words)),
                  empty_positive=int(not blank and not any(w["text"] for w in words)))
    if ref["code_indices"]:
        ok = all(details[i]["isolated_correct"] for i in ref["code_indices"])
        counts.update(singles=geom["singles"], pairs=geom["pairs"],
                      single_exact=int(ok and geom["singles"]), pair_exact=int(ok and geom["pairs"]))
    return counts, details


@dataclass
class Observation:
    geometry: Counter
    terms: list
    cuts: set
    rows: dict
    reads: dict
    details: dict


def observe(ref, rows, line, delta):
    boxes = [w["box"] for w in rows[SEEDS[0]]]
    check(all([w["box"] for w in rows[s]] == boxes for s in SEEDS), "Reader-dependent boxes")
    cuts = set(m.partition(line, boxes))
    shape = geometry(ref, rows[SEEDS[0]], delta, line.gaps, cuts)
    reads, details = {}, {}
    for s in SEEDS:
        reads[s], details[s] = reading(ref, rows[s], shape)
    return Observation(*shape[:2], cuts, rows, reads, details)


def shifts(a, b, names):
    """Count each status change separately. An increase in an error means more errors."""
    c = Counter()
    for name in names:
        if name in a or name in b:
            c[name+"_gained"] = int(a[name] == 0 and b[name] == 1)
            c[name+"_lost"] = int(a[name] == 1 and b[name] == 0)
    return c


def compare(old, new):
    a, b = old.geometry, new.geometry
    c = shifts(a, b, ("partition_exact", "single_isolated", "single_split", "pair_separate",
                      "pair_split", "joined", "central_cut", "false_foreground"))
    c.update(bands=1, retained=int(a["partition_exact"] and b["partition_exact"]),
             changed_cuts=int(old.cuts != new.cuts), added=len(new.cuts-old.cuts),
             removed=len(old.cuts-new.cuts), separate_to_join=int(a["pair_separate"] and b["joined"]))
    terms = []
    for x, y in zip(old.terms, new.terms, strict=True):
        detail = shifts(x, y, ("located", "isolated", "split", "joined", "untouched",
                               "left_missed", "right_missed"))
        detail["gold"] = 1
        terms.append(detail)
    # The candidate list is identical. Attribute each true space to its left owner.
    missed = sum(t["right_missed_gained"] for t in terms)
    fixed = sum(t["right_missed_lost"] for t in terms)
    c.update(new_miss=missed, fixed_miss=fixed,
             new_false=c["added"]-fixed, fixed_false=c["removed"]-missed)
    check(c["new_false"] >= 0 and c["fixed_false"] >= 0, "Inconsistent cut comparison")
    reads, details = {}, {}
    for s in SEEDS:
        left, right = old.reads[s], new.reads[s]
        r = shifts(left, right, ("complete", "single_exact", "pair_exact", "blank_correct", "blank_text"))
        r.update(bands=1, exact_pair_to_join=int(left["pair_exact"] and b["joined"]))
        details[s] = []
        for x, y in zip(old.details[s], new.details[s], strict=True):
            detail = shifts(x, y, ("correct", "isolated_correct", "digit_exact", "digit_value"))
            detail.update(gold=1, retained=int(x["correct"] and y["correct"]))
            r.update(detail)
            details[s].append(detail)
        boxes = {tuple(w["box"]): w for w in old.rows[s]}
        for w in new.rows[s]:
            previous = boxes.get(tuple(w["box"]))
            if previous is not None:
                r.update(same_box=1, changed_text=int(previous["text"] != w["text"]),
                         changed_nfc=int(ev.nfc(previous["text"]) != ev.nfc(w["text"])),
                         changed_score=int(previous["score"] != w["score"]))
        reads[s] = r
    return Observation(c, terms, set(), {}, reads, details)


class Tables:
    def __init__(self):
        self.geometry = defaultdict(Counter)
        self.seeds = {s: defaultdict(Counter) for s in SEEDS}

    def add(self, scopes, geom, reads):
        scopes = tuple(scopes)
        m.add(self.geometry, scopes, geom)
        for s in SEEDS:
            m.add(self.seeds[s], scopes, reads[s])

    def line(self, ref, obs):
        self.add(line_scopes(ref), obs.geometry, obs.reads)
        for i, terms in enumerate(obs.terms):
            self.add(word_scopes(ref, i), terms, {s: obs.details[s][i] for s in SEEDS})

    def merge(self, group):
        for scope, counts in group["geometry"].items():
            self.geometry[scope].update(counts)
        for seed in SEEDS:
            for scope, counts in group["seeds"][seed].items():
                self.seeds[seed][scope].update(counts)

    def result(self):
        return dict(geometry=dict(self.geometry), **m.pooled(self.seeds))


def page_ids(pages, refs, pixels):
    """Check dimensions, membership, coordinates and the hash of the stacked L pixels."""
    expected = {(v, c) for v in panel.k.VIEWS for c in panel.k.CODES}
    check(len(pages) == 16 and {(p["spacing"], p["view"]) for p in pages} == expected,
          "Missing or repeated page combination")
    seen = Counter()
    for page in pages:
        ids, kinds, y, h = [], set(), 0, sha256()
        for line in page["lines"]:
            i = line["id"]
            ref = refs[i]
            kind = ref["kind"]
            view = page["view"] if kind == "target" else "negative" if ref["blank"] else page["spacing"]
            words = [dict(text=w["text"], box=[x, v+y, u, b+y])
                     for w in ref["words"] for x, v, u, b in [w["box"]]]
            check(ref["group"] == page["group"] and ref["view"] == view and page["width"] == ref["width"]
                  and line["crop"] == [0, y, ref["width"], y+ref["height"]] and line["words"] == words,
                  "Invalid line placement")
            h.update(pixels[i])
            kinds.add(kind)
            ids.append(i)
            y += ref["height"]
        check(y == page["height"] and len(ids) == 6 and kinds == {*panel.k.KINDS, "target", "negative"}
              and h.hexdigest() == page["pixel_sha256"], "Incomplete or changed page")
        seen.update(ids)
        yield page, ids
    check(all(seen[i] == (16 if r["blank"] else 4) for i, r in refs.items()), "Wrong page reuse count")


def page_counts(refs, ids, observations):
    by_kind = {refs[i]["kind"]: observations[i] for i in ids}
    geom = Counter(pages=1, exact=int(all(o.geometry["partition_exact"] for o in by_kind.values())))
    reads = {}
    for s in SEEDS:
        ok = {k: bool(obs.reads[s]["complete"]) for k, obs in by_kind.items()}
        ordinary = all(ok[k] for k in panel.k.KINDS)
        reads[s] = Counter(pages=1, exact=int(all(ok.values())), negative_failed=int(not ok["negative"]),
                           ordinary_only=int(not ordinary and ok["target"] and ok["negative"]),
                           target_only=int(ordinary and not ok["target"] and ok["negative"]),
                           both=int(not ordinary and not ok["target"] and ok["negative"]))
    return geom, reads


def group_counts(root, rows, pages, streams, paired):
    tables = {a: Tables() for a in ARMS}
    refs, pixels = {}, {}
    current = {a: {} for a in ARMS}
    for j, ref, item in rows:
        i = ref["id"]
        refs[i] = ref
        array = ink.load_image(root/"inputs", item)
        pixels[i] = array.tobytes()
        line = m.robust_ink.RobustLine.observe(array)
        cfg = dict(ref, dimensions=array.shape[::-1], ruled=ref["paper"] == "rule")
        bg, _ = panel.canvas(cfg, ref["kind"])
        delta = array != np.asarray(bg)
        for a in ARMS:
            words = {s: m.decode(streams[a][s][j], item) for s in SEEDS}
            current[a][i] = observe(ref, words, line, delta)
            tables[a].line(ref, current[a][i])
        for a in paired:
            paired[a].line(ref, compare(current[a][i], current["varied"][i]))
    for page, ids in page_ids(pages, refs, pixels):
        sp, code = page["spacing"], page["view"]
        scopes = [(s, 1) for s in ("pages", "pages/"+sp, "pages/"+code, "pages/"+sp+"/"+code)]
        seen = {a: page_counts(refs, ids, current[a]) for a in ARMS}
        for a in ARMS:
            tables[a].add(scopes, *seen[a])
        for a in paired:
            geom, reads = seen[a]
            new_geom, new_reads = seen["varied"]
            moves = shifts(geom, new_geom, ("exact",))
            moves["pages"] = 1
            changes = {}
            for s in SEEDS:
                changes[s] = shifts(reads[s], new_reads[s], ("exact",))
                changes[s]["pages"] = 1
            paired[a].add(scopes, moves, changes)
    return {a: t.result() for a, t in tables.items()}


# The primary endpoint uses one observation per distinct ordinary band.
# Text endpoints pool all three seeds within source before resampling.
RATES = {
    "ordinary_partition": ("geometry", "ordinary", "partition_exact", "bands"),
    **{"partition_"+v: ("geometry", root+"/"+v, "partition_exact", "bands")
       for root, views in (("spacing", panel.k.VIEWS), ("ordinary", panel.k.KINDS)) for v in views},
    "ordinary_numeric_isolation": ("geometry", "ordinary/numeric", "isolated", "gold"),
    "ordinary_numeric_split": ("geometry", "ordinary/numeric", "split", "gold"),
    "ordinary_numeric_join": ("geometry", "ordinary/numeric", "joined", "gold"),
    "single_isolated": ("geometry", "target", "single_isolated", "singles"),
    "single_split": ("geometry", "target", "single_split", "singles"),
    "pair_separate": ("geometry", "target", "pair_separate", "pairs"),
    "pair_join": ("geometry", "target", "joined", "pairs"),
    "page_partition": ("geometry", "pages", "exact", "pages"),
    "placed": ("pooled", "placed", "correct", "gold"),
    "ordinary_words": ("pooled", "ordinary", "correct", "gold"),
    "ordinary_lines": ("pooled", "ordinary", "complete", "bands"),
    "amount_ascii": ("pooled", "amount/ascii", "correct", "gold"),
    "amount_bengali": ("pooled", "amount/bengali", "correct", "gold"),
    "target_words": ("pooled", "target", "correct", "gold"),
    "single_exact": ("pooled", "target", "single_exact", "singles"),
    "pair_exact": ("pooled", "target", "pair_exact", "pairs"),
    "codes": ("pooled", "role/code", "correct", "gold"),
    "pages": ("pooled", "pages", "exact", "pages"),
    "plain_blank": ("pooled", "negative/plain", "blank_correct", "bands"),
    "ruled_blank": ("pooled", "negative/rule", "blank_correct", "bands"),
}


def rate_data(table):
    result = []
    for level, scope, hit, total in RATES.values():
        values = [table[a][level].get(scope, Counter()) for a in ARMS]
        den = values[0][total]
        check(all(v[total] == den and 0 <= v[hit] <= den for v in values), "Unpaired rate denominator")
        result.append([*(v[hit] for v in values), den])
    return result


def intervals(grouped):
    """Joint draws across reader seeds, conditions, page uses and endpoints."""
    data = np.asarray([grouped[g] for g in sorted(grouped)], dtype=np.int64)
    n = len(data)
    rng = np.random.Generator(np.random.PCG64(5901))
    draws = rng.integers(0, n, (DRAWS, n))
    weights = np.array([np.bincount(d, minlength=n) for d in draws])
    sampled = (weights @ data.reshape(n, -1)).reshape(DRAWS, *data.shape[1:])
    estimates = {a: {} for a in ARMS[:-1]}
    for j, rate in enumerate(RATES):
        total = data[:, j].sum(axis=0)
        s = sampled[:, j]
        check(total[-1] > 0 and (s[:, -1] > 0).all(), "Empty resampled population")
        for i, arm in enumerate(ARMS[:-1]):
            diff = data[:, j, -2]-data[:, j, i]
            values = 100*(s[:, -2]-s[:, i])/s[:, -1]
            low, high = np.percentile(values, [2.5, 97.5])
            estimates[arm][rate] = dict(n=int(total[-1]), baseline=int(total[i]), varied=int(total[-2]),
                delta_pp=float(100*(total[-2]-total[i])/total[-1]), interval_pp=[float(low), float(high)],
                group_up=int((diff > 0).sum()), group_down=int((diff < 0).sum()),
                group_unchanged=int((diff == 0).sum()))
    return estimates


def verify(methods, contrasts):
    for result in methods.values():
        geom = result["geometry"]
        check(geom["ordinary"]["bands"] == 4096 and geom["target"]["pairs"] == 512
              and geom["target"]["singles"] == 512 and geom["unique"]["spaces"] == 16384
              and geom["unique"]["candidates"] == 103830 and geom["pages"]["pages"] == 4096
              and geom["negative/plain"]["bands"] == geom["negative/rule"]["bands"] == 128
              and geom["role/code"]["gold"] == geom["ordinary/numeric"]["gold"] == 1536
              and geom["amount/ascii"]["gold"] == geom["amount/bengali"]["gold"] == 512
              and geom["unique"]["unassigned_false_cuts"] == 0, "Geometry denominator drift")
        for counts in result["seeds"].values():
            for name, total in (("unique", 21504), ("placed", 86016)):
                c = counts[name]
                check(c["gold"] == c["correct"]+c["missed"]+c["wrong_matched"] == total and
                      c["emitted"] == total-c["missed"]+c["extras"], "Reading denominator drift")
    for a in ARMS[:-1]:
        diff = contrasts["varied-"+a]
        cuts = diff["geometry"]["unique"]
        old, new = (methods[x]["geometry"]["unique"] for x in (a, "varied"))
        check(new["false_cuts"]-old["false_cuts"] == cuts["new_false"]-cuts["fixed_false"]
              and new["missed_cuts"]-old["missed_cuts"] == cuts["new_miss"]-cuts["fixed_miss"],
              "Unbalanced cut comparison")
        for level, name, field in (("geometry", "ordinary", "partition_exact"),
                                   ("pooled", "placed", "correct"), ("pooled", "pages", "exact")):
            c = diff[level][name]
            change = methods["varied"][level][name][field]-methods[a][level][name][field]
            check(change == c[field+"_gained"]-c[field+"_lost"], "Unbalanced paired movement")


def score(root, pin, paths, *, pins):
    root = Path(root)
    groups, pages = load(root, pin)
    streams, proof = files(paths, pins=pins, n=5376)
    totals = {a: Tables() for a in ARMS}
    paired = {a: Tables() for a in ARMS[:-1]}
    rates = {}
    for g in sorted(groups):
        table = group_counts(root, groups[g], pages[g], streams, paired)
        rates[g] = rate_data(table)
        for arm in ARMS:
            totals[arm].merge(table[arm])
    estimates = intervals(rates)
    methods = {a: totals[a].result() for a in ARMS}
    changes = {"varied-"+a: dict(tables.result(), estimates=estimates[a]) for a, tables in paired.items()}
    verify(methods, changes)
    return dict(stage_sha256=pin, predictions_sha256=proof, sources=len(groups), draws=DRAWS,
                methods=methods, paired=changes)
