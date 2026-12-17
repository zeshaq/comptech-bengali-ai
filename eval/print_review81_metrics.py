"""Study 81. Score sealed review decisions on the original printed spacing panel.

The caller verifies the anonymous decision seal, transfer and model receipts.
score(root, paths, pins, decisions) uses #78 paths and pins and one bool
dictionary per anonymous band. True means pass. All reported text and ink
matches use the same Varied 1217 output, independent of the rule.

baseline.geometry and baseline.readings reproduce #78 Varied geometry and
the Varied 1217 seed. In methods, unique counts each band once and placed
counts its actual occurrences even within pages with other bands referred.
pages counts automatic words only on pages where all six bands passed.
All three contain the full reference denominators. "correct_words" means
a text-independent #78 match with correct NFC text. "correct_fields" also
requires isolation. "ordinary_words" means nonnumeric references on any
band. Wrong ordinary words include misses. "correct_words_strict_fields" counts
all correct ordinary words plus isolated correct numeric fields.
Extra claims have no numeric field owner and
are measured by band (including controls), never assigned to a role by
proximity. Overlapping strata are descriptive. No manual outcome is imputed.

Each failed field contributes once, in boundary, wrong_value, script_only,
wrong_surround or script_and_surround. Boundary subflags can overlap.
Band leading strata mark any field with a leading zero, while field strata
use each field's own digits. The target script is the full pattern (before
breaking it into halves). Field script uses only that word's decimal runs.
Unflagged errors include extra claims and can exceed the number of fields.
Fractions are on [0, 1] except this burden. Rates and intervals use percent
and percentage points. Each contrast is later minus earlier in RULES.
"""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

if __package__:
    from . import print_spacing78_metrics as study
else:
    import print_spacing78_metrics as study

check, metric, ev = study.check, study.metric, study.m.ev
RULES = ("all", "single", "readers", "boundaries", "joint")
PAIRS = tuple((b, a) for a, b in combinations(RULES, 2))
DRAWS, SEED = 5000, 8101
PINS = {study: "6363c9a281a7abab35a811028dfb42bfe80dd785a59be4855d5eb50f62780ea8", **study.PINS}
FAILURES = ("boundary", "wrong_value", "script_only", "wrong_surround", "script_and_surround")
FIXED = {"bands", "positive", "controls", "pages", "fields", "words", "ordinary_words"}
RATES = dict(correct_fields=("unique", "correct_fields", "fields"),
             unflagged=("unique", "unflagged", "fields"), referred=("unique", "referred", "bands"),
             positive_passed=("unique", "positive_passed", "positive"),
             passed_pages=("pages", "passed", "pages"), correct_pages=("pages", "correct_pages", "pages"),
             placed_words=("placed", "correct_words", "words"))
CUTS = ("unique", "placed", "pages")


def validate(decisions, n):
    check(type(decisions) is list and len(decisions) == n, "Missing or extra decisions")
    for d in decisions:
        check(type(d) is dict and d.keys() == set(RULES) and all(type(x) is bool for x in d.values())
              and d["all"] and (not d["joint"] or d["boundaries"] and d["readers"])
              and (d["single"] or not (d["readers"] or d["boundaries"])), "Invalid review decisions")


def field(term, read):
    """One known numeric reference, using #78 geometry and unaltered paired reading."""
    if not term["isolated"]:
        failure = "boundary"
    elif read["correct"]:
        failure = None
    elif not read["digit_value"]:
        failure = "wrong_value"
    elif read["script_only"]:
        failure = "script_only"
    elif read["digit_exact"]:
        failure = "wrong_surround"
    else:
        failure = "script_and_surround"
    c = Counter(fields=1, correct_fields=int(failure is None), failed_fields=int(failure is not None),
                missing_fields=read["missed"], split_fields=term["split"], joined_fields=term["joined"],
                untouched_fields=term["untouched"], located_correct_fields=read["correct"],
                digit_value=read["digit_value"], digit_exact=read["digit_exact"], dropped_zero=read["dropped_zero"])
    c.update({k: int(failure == k) for k in FAILURES})
    check(c["correct_fields"] == read["isolated_correct"], "Numeric correctness drift")
    return c


def leading(digits):
    return len(digits) > 1 and int(digits[0]) == 0


def field_scopes(ref, i):
    role = ref["roles"][i]
    digits = ev.digits(ref["words"][i]["text"])
    script = ("ascii" if digits.isascii() else "bengali" if all(c in "০১২৩৪৫৬৭৮৯" for c in digits) else "mixed")
    zero = "yes" if leading(digits) else "no"
    yield "role/"+role
    yield "script/"+script
    yield "leading/"+zero
    yield "role/"+role+"/leading/"+zero
    yield "role/"+role+"/script/"+script
    if ref["kind"] == "target":
        yield "target/script/"+ref["script"]
        yield "target/view/"+ref["view"]
        yield "target/shape/"+("one" if len(ref["code_indices"]) == 1 else "two")
    else:
        yield "spacing/"+ref["view"]
        yield "spacing/"+ref["view"]+"/role/"+role


def band_scopes(ref, fields):
    for name, _ in metric.line_scopes(ref):
        if name not in ("unique", "placed"):
            yield name
    if not fields:
        yield "without_digits"
        return
    yield "with_digits"
    for role in sorted({ref["roles"][i] for i in fields}):
        yield "role/"+role
    zero = any(leading(ev.digits(ref["words"][i]["text"])) for i in fields)
    yield "leading/"+("yes" if zero else "no")
    if ref["kind"] == "target":
        pitch, shape = ref["view"].split("_")
        yield "target/shape/"+shape
        yield "target/pitch/"+pitch
        digits = ev.values("".join(ev.digits(ref["words"][i]["text"]) for i in ref["code_indices"]))
        mid = ref["pivot"]
        yield "target/halves/"+("same" if digits[:mid] == digits[mid:] else "different")


def band(ref, words, shape, reading):
    """Compute the ungated counts once. No term role or reference affects a decision."""
    geom, terms, match = shape
    counts, details = reading
    numeric = {i for i, w in enumerate(ref["words"]) if ev.digits(w["text"])}
    fields = {i: field(terms[i], details[i]) for i in sorted(numeric)}
    ordinary = [r for i, r in enumerate(details) if i not in numeric]
    digit_outputs = {j for j, w in enumerate(words) if ev.digits(w["text"])}
    extra = len(digit_outputs-set(match.values()))
    misplaced = sum(j in digit_outputs for i, j in match.items() if i not in numeric)
    missing = sum(c["missed"] for c in ordinary)
    wrong = sum(c["wrong_matched"] for c in ordinary)
    c = Counter(bands=1, positive=geom["positive"], controls=geom["negatives"],
                partition_exact=geom["partition_exact"], complete=counts["complete"], words=geom["gold"],
                located=geom["located"], missed=geom["missed"], emitted=geom["emitted"], extras=geom["extras"],
                correct_words=counts["correct"], isolated_correct_words=counts["isolated_correct"],
                ordinary_words=len(ordinary), correct_ordinary=len(ordinary)-missing-wrong,
                wrong_ordinary=missing+wrong, missed_ordinary=missing, wrong_matched_ordinary=wrong,
                isolated_correct_ordinary=sum(r["isolated_correct"] for r in ordinary),
                extra_claims=extra+misplaced, extra_unmatched=extra, extra_nonnumeric=misplaced,
                fields=0, correct_fields=0, failed_fields=0)
    for f in fields.values():
        c.update(f)
    c["correct_words_strict_fields"] = c["correct_ordinary"]+c["correct_fields"]
    c["unflagged"] = c["failed_fields"]+c["extra_claims"]
    c["unflagged_bands"] = int(c["unflagged"] > 0)
    c["correct_bands"] = int(c["partition_exact"] and c["complete"] and not c["unflagged"])
    check(c["fields"] == counts["digit_words"] and c["extra_nonnumeric"] == counts["unexpected_digit_words"]
          and c["correct_words"] == c["correct_ordinary"]+c["located_correct_fields"]
          and c["isolated_correct_words"] == c["correct_fields"]+c["isolated_correct_ordinary"],
          "Inconsistent field ownership")
    return c, fields


def automatic(counts, passed):
    """Allow automatic credit or error only on passed units. Preserve every denominator."""
    c = Counter({k: v if passed or k in FIXED else 0 for k, v in counts.items()})
    if "bands" in c or "pages" in c:
        c.update(passed=int(passed), referred=int(not passed))
    if "bands" in c:
        c.update(positive_passed=c["positive"]*passed, controls_passed=c["controls"]*passed)
    for name in ("words", "ordinary_words", "fields"):
        if name in c:
            c["referred_"+name] = 0 if passed else c[name]
    return c


def transitions(a, b, cut):
    """Comparisons are paired on the same unchanged output, including both directions."""
    c = Counter(passed_both=a["passed"]*b["passed"], referred_both=a["referred"]*b["referred"])
    more = ("correct_pages",) if cut == "pages" else ("correct_bands", "positive_passed", *FAILURES)
    for key in ("passed", "referred", "correct_fields", "failed_fields", "extra_claims", "unflagged",
                "wrong_ordinary", "correct_words", *more):
        delta = b[key]-a[key]
        c[key+"_gained"], c[key+"_lost"] = max(0, delta), max(0, -delta)
    return c


class Tables:
    def __init__(self):
        self.baseline = dict(geometry=defaultdict(Counter), readings=defaultdict(Counter))
        self.methods = {k: dict(unique=Counter(), placed=Counter(), pages=Counter(),
                                bands_by=defaultdict(Counter), fields_by=defaultdict(Counter),
                                pages_by=defaultdict(Counter)) for k in RULES}
        self.paired = {b+"-"+a: {cut: Counter() for cut in CUTS} for b, a in PAIRS}

    def original(self, scopes, geom, reading):
        scopes = tuple(scopes)
        study.m.add(self.baseline["geometry"], scopes, geom)
        study.m.add(self.baseline["readings"], scopes, reading)

    def add(self, group, cut, raw, decisions, scopes, *, copies=1):
        scopes = tuple(scopes)
        by = "pages_by" if cut == "pages" else "bands_by"
        results = {k: automatic(raw, decisions[k]) for k in RULES}
        for rule, counts in results.items():
            for name in scopes:
                self.methods[rule][by][name].update(counts)
            for level, data in expand(cut, copies, counts):
                self.methods[rule][level].update(data)
                group[rule][level].update(data)
        for b, a in PAIRS:
            moves = transitions(results[a], results[b], cut)
            for level, data in expand(cut, copies, moves):
                self.paired[b+"-"+a][level].update(data)


def expand(cut, copies, counts):
    yield cut, counts
    if cut == "unique":
        yield "placed", {k: v*copies for k, v in counts.items()}


def page_counts(refs, ids, bands, tables, page):
    """Retain #78's separate page-level text and partition counters for the cross-check."""
    ok = {refs[i]["kind"]: bool(bands[i]["complete"]) for i in ids}
    ordinary = all(ok[k] for k in study.panel.k.KINDS)
    partition = all(bands[i]["partition_exact"] for i in ids)
    geom = Counter(pages=1, exact=int(partition))
    read = Counter(pages=1, exact=int(all(ok.values())), negative_failed=int(not ok["negative"]),
                   ordinary_only=int(not ordinary and ok["target"] and ok["negative"]),
                   target_only=int(ordinary and not ok["target"] and ok["negative"]),
                   both=int(not ordinary and not ok["target"] and ok["negative"]))
    sp, view = page["spacing"], page["view"]
    scopes = ("pages", "pages/"+sp, "pages/"+view, "pages/"+sp+"/"+view)
    tables.original(((k, 1) for k in scopes), geom, read)
    c = Counter(pages=1, partition_exact=geom["exact"], complete=read["exact"])
    for key in ("fields", "correct_fields", "failed_fields", "extra_claims", "unflagged",
                "words", "correct_words", "correct_words_strict_fields", "isolated_correct_words",
                "ordinary_words", "wrong_ordinary"):
        c[key] = sum(bands[i][key] for i in ids)
    c["correct_pages"] = int(partition and all(ok.values()) and c["unflagged"] == 0)
    c["wrong_pages"] = 1-c["correct_pages"]
    c["unflagged_pages"] = int(c["unflagged"] > 0)
    check(c["correct_pages"] == all(bands[i]["correct_bands"] for i in ids), "Incorrect automatic page")
    return c, scopes[1:]


def group(root, rows, pages, stream, decisions, tables):
    """One source. Placement weights are checked against all sixteen maps by page_ids."""
    refs, pixels, bands, flags = {}, {}, {}, {}
    totals = {k: {cut: Counter() for cut in CUTS} for k in RULES}
    for j, ref, item in rows:
        i = ref["id"]
        check(i not in refs, "Repeated band")
        refs[i], flags[i] = ref, decisions[j]
        array = study.ink.load_image(root/"inputs", item)
        pixels[i] = array.tobytes()
        line = study.m.robust_ink.RobustLine.observe(array)
        config = dict(ref, dimensions=array.shape[::-1], ruled=ref["paper"] == "rule")
        bg, _ = study.panel.old.canvas(config, ref["kind"])
        words = study.m.decode(stream[j], item)
        cuts = set(study.m.partition(line, [w["box"] for w in words]))
        shape = metric.geometry(ref, words, array != np.asarray(bg), line.gaps, cuts)
        reading = metric.reading(ref, words, shape)
        tables.original(metric.line_scopes(ref), shape[0], reading[0])
        for idx, term in enumerate(shape[1]):
            tables.original(metric.word_scopes(ref, idx), term, reading[1][idx])
        bands[i], fields = band(ref, words, shape, reading)
        tables.add(totals, "unique", bands[i], flags[i], band_scopes(ref, fields),
                   copies=16 if ref["blank"] else 4)
        for idx, counts in fields.items():
            scopes = tuple(field_scopes(ref, idx))
            for rule in RULES:
                data = automatic(counts, flags[i][rule])
                for name in scopes:
                    tables.methods[rule]["fields_by"][name].update(data)
    for page, ids in metric.page_ids(pages, refs, pixels):
        raw, scopes = page_counts(refs, ids, bands, tables, page)
        passes = {k: all(flags[i][k] for i in ids) for k in RULES}
        tables.add(totals, "pages", raw, passes, scopes)
    return rate_data(totals)


def rate_data(group):
    data = []
    for cut, key, den in RATES.values():
        values = [group[k][cut] for k in RULES]
        n = values[0][den]
        check(all(c[den] == n and c[key] >= 0 and (key == "unflagged" or c[key] <= n) for c in values),
              "Changed rate denominator")
        data.append([*(c[key] for c in values), n])
    return data


def estimate(groups, draws=DRAWS):
    """Resample source groups, then pool counts before division. Reuse the same draws throughout."""
    data = np.asarray([groups[k] for k in sorted(groups)], dtype=np.int64)
    n = len(data)
    check(data.shape == (n, len(RATES), len(RULES)+1) and n > 0 and draws >= 2, "Invalid group totals")
    rng = np.random.Generator(np.random.PCG64(SEED))
    indices = rng.integers(0, n, (draws, n))
    weights = np.asarray([np.bincount(ids, minlength=n) for ids in indices])
    sampled = (weights @ data.reshape(n, -1)).reshape(draws, *data.shape[1:])
    check((sampled[:, :, -1] > 0).all(), "Empty resample")
    estimates = {}
    for b, a in PAIRS:
        old, new = RULES.index(a), RULES.index(b)
        rates = 100*(sampled[:, :, new]-sampled[:, :, old])/sampled[:, :, -1]
        limits = np.percentile(rates, (2.5, 97.5), axis=0, method="linear")
        result = estimates[b+"-"+a] = {}
        for j, key in enumerate(RATES):
            den = int(data[:, j, -1].sum())
            change = data[:, j, new]-data[:, j, old]
            delta = int(change.sum())
            result[key] = dict(n=den, before=int(data[:, j, old].sum()), after=int(data[:, j, new].sum()),
                               delta=delta, delta_pp=100*delta/den, interval_pp=limits[:, j].tolist(),
                               up=int((change > 0).sum()), down=int((change < 0).sum()), tied=int((change == 0).sum()))
    return estimates


def gates(c):
    status = dict(zero_failures=c["failed_fields"] == 0, zero_extras=c["extra_claims"] == 0,
                  field_coverage=c["fields"] > 0 and 100*c["correct_fields"] >= 95*c["fields"],
                  positive_coverage=c["positive"] > 0 and 100*c["positive_passed"] >= 90*c["positive"])
    return dict(status, advance=all(status.values()))


def reconcile(tables, estimates):
    """Check the complete frozen population and link it to the underlying #78 counters."""
    methods = tables.methods
    g, r = tables.baseline["geometry"], tables.baseline["readings"]
    check(g["unique"]["candidates"] == study.GAPS and g["unique"]["spaces"] == 16384
          and g["unique"]["unassigned_false_cuts"] == 0 and g["ordinary"]["bands"] == 4096
          and g["target"]["pairs"] == g["target"]["singles"] == 512
          and g["negative/plain"]["bands"] == g["negative/rule"]["bands"] == 128, "Changed panel")
    all_pass = methods["all"]
    for cut, n in (("unique", 21504), ("placed", 86016)):
        c = all_pass[cut]
        check(c["words"] == n == g[cut]["gold"] == r[cut]["gold"]
              and c["fields"] == r[cut]["digit_words"] and c["correct_words"] == r[cut]["correct"]
              and c["isolated_correct_words"] == r[cut]["isolated_correct"]
              and all(c[k] == g[cut][k] for k in ("partition_exact", "located", "extras", "missed", "emitted"))
              and n == c["located"]+c["missed"] == c["correct_words"]+r[cut]["wrong_matched"]+c["missed"]
              and c["emitted"] == c["located"]+c["extras"], "Baseline counting drift")
    for role, n in (("number", 512), ("price", 512), ("stock", 512), ("code", 1536)):
        key = "role/"+role
        c = all_pass["fields_by"][key]
        check(c["fields"] == r[key]["digit_words"] == n and c["correct_fields"] == r[key]["isolated_correct"],
              "Numeric reference or ownership drift")
    check(all_pass["pages"]["partition_exact"] == g["pages"]["exact"]
          and all_pass["pages"]["complete"] == r["pages"]["exact"], "Baseline page drift")
    for values in methods.values():
        u, p, pages = (values[key] for key in CUTS)
        check(u["positive"] == 5120 and u["bands"] == 5376 and u["fields"] == 3072 and u["words"] == 21504
              and p["bands"] == 24576 and pages["pages"] == 4096 and pages["words"] == p["words"] == 86016
              and p["fields"] == pages["fields"] == 12288 and pages["correct_words"] <= p["correct_words"]
              and pages["correct_pages"]+pages["wrong_pages"] == pages["passed"], "Incomplete comparison")
        for c in (u, p, pages, *values["bands_by"].values(), *values["pages_by"].values()):
            check(c["passed"]+c["referred"] == c["bands"]+c["pages"]
                  and c["fields"] == c["correct_fields"]+c["failed_fields"]+c["referred_fields"]
                  and c["unflagged"] == c["failed_fields"]+c["extra_claims"]
                  and c["words"] == c["ordinary_words"]+c["fields"]
                  and c["words"] >= c["correct_words"]+c["referred_words"]
                  and c["isolated_correct_words"] <= c["correct_words_strict_fields"] <= c["correct_words"]
                  and c["words"] == c["referred_words"]+c["correct_words_strict_fields"]
                  + c["wrong_ordinary"]+c["failed_fields"], "Lost automatic outcome")
            if "bands" in c:
                check(c["passed"] == c["positive_passed"]+c["controls_passed"]
                      and c["extra_claims"] == c["extra_unmatched"]+c["extra_nonnumeric"]
                      and c["ordinary_words"] == c["correct_ordinary"]+c["wrong_ordinary"]+c["referred_ordinary_words"]
                      and c["failed_fields"] == sum(c[k] for k in FAILURES), "Unbalanced review movement")
        for c in values["fields_by"].values():
            check(c["failed_fields"] == sum(c[k] for k in FAILURES)
                  and c["fields"] == c["correct_fields"]+c["failed_fields"]+c["referred_fields"],
                  "Field category drift")
        for names in (("leading/yes", "leading/no"), ("script/ascii", "script/bengali", "script/mixed"),
                      ("role/number", "role/price", "role/stock", "role/code")):
            for key in ("fields", "correct_fields", "failed_fields", "referred_fields"):
                check(sum(values["fields_by"].get(name, Counter())[key] for name in names) == u[key],
                      "Lost field stratum")
    for b, a in PAIRS:
        name = b+"-"+a
        for cut, moves in tables.paired[name].items():
            left, right = methods[a][cut], methods[b][cut]
            check(moves["passed_both"]+moves["passed_lost"] == left["passed"]
                  and moves["referred_both"]+moves["passed_gained"] == left["referred"]
                  and (name == "boundaries-readers" or moves["passed_gained"] == 0),
                  "Changed review pairing")
            for field in moves:
                if field.endswith("_gained"):
                    key = field.removesuffix("_gained")
                    check(moves[field]-moves[key+"_lost"] == right[key]-left[key], "Paired count drift")
        for k, (cut, key, den) in RATES.items():
            left, right = methods[a][cut], methods[b][cut]
            point = estimates[name][k]
            check(point["n"] == left[den] == right[den] and point["before"] == left[key]
                  and point["after"] == right[key] and point["delta"] == right[key]-left[key]
                  and point["up"]+point["down"]+point["tied"] == 256, "Resampled count drift")


def score(root, paths, pins, decisions):
    """Aggregate only, with the decision seal and runner provenance verified separately by the caller."""
    validate(decisions, 5376)
    check(all(study.ink.digest(Path(mod.__file__)) == pin for mod, pin in PINS.items()), "Changed scoring code")
    stream = study.files(paths, pins)["varied"][1217]
    root = Path(root)
    groups, pages = study.panel.load(root, study.PACK)
    check(sorted(j for rows in groups.values() for j, _, _ in rows) == list(range(len(decisions))),
          "Decision alignment changed")
    tables = Tables()
    data = {k: group(root, groups[k], pages[k], stream, decisions, tables) for k in sorted(groups)}
    estimates = estimate(data)
    reconcile(tables, estimates)
    for values in tables.methods.values():
        values["rates"] = {k: 100*values[cut][key]/values[cut][den] for k, (cut, key, den) in RATES.items()}
        values["gates"] = gates(values["unique"])
    joint = tables.methods["joint"]
    keys = ("fields", "correct_fields", "failed_fields", "extra_claims", "unflagged")
    primary = {k: joint["unique"][k] for k in keys}
    primary["fraction"] = primary["unflagged"]/primary["fields"]
    return dict(stage=study.PACK, predictions=pins, sources=len(groups), baseline=tables.baseline,
                methods=tables.methods, paired=tables.paired, estimates=estimates, primary=primary,
                gates=joint["gates"], bootstrap=dict(draws=DRAWS, seed=SEED, method="PCG64", percentile="linear"))
