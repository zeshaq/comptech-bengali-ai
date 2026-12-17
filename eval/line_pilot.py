"""Paired training-only BN line pilot. CPU, aggregate output, no image/model dependencies.

reference(lab) loads the pinned private line map. compare(refs, logical_file,
reordered_file) returns strict (primary) and all results. Percentages pool
counts across lines. Changes are reordered minus logical in percentage points.
Folder entries follow the eight anonymous split ranks, identical across cuts.
Literal is pre-normalization. NFC recomposes the raw output. Exact, errors
and conjunct recall use gcer.norm(hn(s)). Digits compare raw ordered decimal
characters with leading zeros preserved. The script check requires both
values and scripts. The no-digit check counts an invented digit anywhere.
A gained event went from false to true, including adverse events.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations_with_replacement
import json
from math import factorial, prod
from pathlib import Path
from unicodedata import normalize

if __package__:
    from . import gcer, hw_score
else:
    import gcer
    import hw_score

SUMMARY = "e4d31d740fd1c23366b01b39245df986ec5257c6aa677435046474af6a8b32df"
NORMALIZERS = {gcer: "f66f744e2987b738f0628bdec4e56ad9d571787872e162253626c025e039933e",
               hw_score: "680e8644d76fbe2d647a87d3a7fd211c2234304bd9833950351bc1f6372cb506"}
BUCKETS = {512: 242, 768: 394, 1024: 66}
RATES = {"ger": ("g_err", "g_ref"), "cer": ("cp_err", "cp_ref"), "wer": ("w_err", "w_ref"),
         "exact": ("exact", "n"), "literal": ("literal", "n"), "nfc": ("nfc", "n"),
         "conjunct_recall": ("conj_ok", "conj_ref"), "digit_value": ("value_ok", "digit_refs"),
         "digit_script": ("digits_ok", "digit_refs"), "invented": ("invented_digits", "no_digit_refs")}


@dataclass(frozen=True, repr=False)
class Line:
    bucket: int
    slot: int
    folder: int
    strict: bool
    text: str


@dataclass(frozen=True, repr=False)
class References:
    characters: str
    lines: tuple[Line, ...]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def pinned(path, expected):
    check(path.is_file() and not path.is_symlink(), "Missing local file")
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == expected, "Unexpected line pilot input")
    return raw


def reference(root):
    """The summary digest pins the original manifest, index, vocabulary and blind array manifest."""
    stage = Path(root) / "lines47"
    summary = json.loads(pinned(stage / "summary.json", SUMMARY))
    for module, digest in NORMALIZERS.items():
        pinned(Path(module.__file__), digest)
    blind = stage / "blind"
    hashes = json.loads(pinned(blind / "hashes.json", summary["blind_sha256"]))
    for name, digest in hashes["sha256"].items():
        pinned(blind / name, digest)
    chars = json.loads(pinned(stage / "vocabulary.json", summary["vocabulary_sha256"]))["characters"]
    index = pinned(stage / "index.jsonl", summary["index_sha256"])
    source = pinned(Path(root) / "verified-full/train/manifest.jsonl", summary["training_sha256"])
    selected = {}
    for i, (row, key) in enumerate(zip(source.splitlines(), index.splitlines(), strict=True)):
        item = json.loads(key)
        check(item["index"] == i, "Bad source mapping")
        if item["split"] == "blind":
            doc = json.loads(row)
            selected[item["bucket"], item["slot"]] = doc["writer"], item["strict"], doc["ref"]
    writers = {w for w, _, _ in selected.values()}
    order = sorted(writers, key=lambda w: sha256(("bn-hand-lines-v1/" + w).encode()).digest())
    lines = tuple(Line(b, i, order.index(w), s, text) for (b, i), (w, s, text) in sorted(selected.items()))
    check(sorted(selected) == [(b, i) for b, n in BUCKETS.items() for i in range(n)]
          and len(chars) == len(set(chars)) == 161 and sum(x.strict for x in lines) == 564
          and len(order) == len({x.folder for x in lines if x.strict}) == 8, "Bad blind inventory")
    return References(chars, lines)


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), "Duplicate JSON property")
    return obj


def predictions(refs, path):
    """Reject dropped, duplicate, reordered, padded, non-integer or out-of-range IDs."""
    path = Path(path)
    check(path.is_file() and not path.is_symlink(), "Missing local predictions")
    rows = path.read_bytes().splitlines()
    check(len(rows) == len(refs.lines), "Incomplete prediction stream")
    texts = []
    for line, row in zip(refs.lines, rows, strict=True):
        item = json.loads(row.decode("utf-8"), object_pairs_hook=unique)
        check(type(item) is dict and item.keys() == {"bucket", "slot", "ids"}
              and type(item["bucket"]) is type(item["slot"]) is int
              and (item["bucket"], item["slot"]) == (line.bucket, line.slot), "Wrong prediction order")
        ids = item["ids"]
        check(type(ids) is list and len(ids) <= line.bucket // 4
              and all(type(i) is int and 1 <= i <= len(refs.characters) for i in ids), "Bad collapsed IDs")
        # Already collapsed and in logical order. Repeated IDs are real repeated characters.
        texts.append("".join(refs.characters[i-1] for i in ids))
    return texts


def normalized(s):
    return gcer.norm(hw_score.hn(s))


def digits(s):
    return tuple(c for c in s if c.isdecimal())


def measure(text, raw, chars):
    """Exact before cleanup, then gcer.evaluate alignment on one hn pass per side."""
    ref, hyp = normalized(text), normalized(raw)
    clusters = gcer.seg(ref)
    ge, ok = gcer.levenshtein_ops(clusters, gcer.seg(hyp))
    ce, _ = gcer.levenshtein_ops(ref, hyp)
    we, _ = gcer.levenshtein_ops(ref.split(), hyp.split())
    rd, hd = digits(text), digits(raw)
    values_ok = tuple(map(int, rd)) == tuple(map(int, hd))
    literal_nfc = normalize("NFC", raw)
    unseen = [i for i, c in enumerate(text) if c not in chars]
    aligned = gcer.levenshtein_ops(text, literal_nfc)[1] if unseen else []
    counts = Counter(n=1, literal=text == raw, nfc=text == literal_nfc, exact=ref == hyp,
                     conj_ok=0, conj_ref=0, unseen_cp_ok=sum(aligned[i] for i in unseen),
                     empty_ids=not raw, empty_output=not hyp, empty_ref=not ref,
                     nonempty_on_empty=not ref and bool(hyp), empty_on_nonempty=bool(ref) and not hyp,
                     cp_err=ce, cp_ref=len(ref), w_err=we, w_ref=len(ref.split()), g_err=ge, g_ref=len(clusters),
                     digit_refs=bool(rd), no_digit_refs=not rd, digits_ok=bool(rd) and rd == hd,
                     value_ok=bool(rd) and values_ok, script_only=values_ok and rd != hd,
                     invented_digits=not rd and bool(hd), unseen_lines=bool(unseen), unseen_cp=len(unseen),
                     unseen_wrong=bool(unseen) and ref != hyp)
    for unit, good in zip(clusters, ok, strict=True):
        kind = gcer.conj_class(unit)
        if kind:
            counts.update(conj_ref=1, conj_ok=int(good))
            counts["conj_ref_" + kind] += 1
            counts["conj_ok_" + kind] += int(good)
    return counts


def transitions(x, y, left, right):
    a, b = digits(x), digits(y)
    changed_values = tuple(map(int, a)) != tuple(map(int, b))
    out = Counter(changed_raw=x != y, changed_normalized=normalized(x) != normalized(y),
                  changed_values=changed_values, changed_script_only=a != b and not changed_values,
                  fewer_g=right["g_err"] < left["g_err"], more_g=right["g_err"] > left["g_err"],
                  tied_g=right["g_err"] == left["g_err"])
    for key in ("literal", "exact", "value_ok", "digits_ok", "invented_digits", "empty_output"):
        out[key + "_gained"] = int(right[key] > left[key])
        out[key + "_lost"] = int(right[key] < left[key])
    return out


def draws(n):
    """Compress n**n ordered writer draws to multisets with exact multinomial weights."""
    for choice in combinations_with_replacement(range(n), n):
        weights = Counter(choice)
        yield choice, factorial(n) // prod(factorial(w) for w in weights.values())


def intervals(folders):
    """Paired nearest-rank bounds. Skip and count draws without an eligible denominator."""
    n = len(folders)
    samples = list(draws(n))
    result = {}
    for metric, (num, den) in RATES.items():
        groups = [(b[num] - a[num], a[den]) for a, b, _ in folders]
        hist = Counter()
        for choice, weight in samples:
            bottom = sum(groups[k][1] for k in choice)
            if bottom:
                hist[100 * sum(groups[k][0] for k in choice) / bottom] += weight
        total, acc, bounds = hist.total(), 0, []
        for value, weight in sorted(hist.items()):
            for q in (1, 39):
                if acc * 40 < total * q <= (acc + weight) * 40:
                    bounds.append(value)
            acc += weight
        result[metric] = dict(paired_95_pp=bounds or None, undefined_draws=n**n-total)
    return dict(folders=n, draws=n**n, metrics=result)


def summary(a, b, p):
    def stats(c):
        rates = {key: 100*c[val]/c[den] if c[den] else None for key, (val, den) in RATES.items()}
        return dict({k: int(v) for k, v in c.items()}, percent=rates)
    delta = {key: 100*(b[val]-a[val])/a[den] if a[den] else None for key, (val, den) in RATES.items()}
    return dict(logical=stats(a), reordered=stats(b),
                paired=dict({k: int(v) for k, v in p.items()}, delta_pp=delta))


def counters():
    return Counter(), Counter(), Counter()


def compare(refs, logical_path, reordered_path):
    """Retain every blind line, including empty predictions and unseen reference characters."""
    x, y = predictions(refs, logical_path), predictions(refs, reordered_path)
    by_folder = {key: defaultdict(counters) for key in ("strict", "all")}
    for line, before, after in zip(refs.lines, x, y, strict=True):
        a, b = (measure(line.text, raw, refs.characters) for raw in (before, after))
        pair = transitions(before, after, a, b)
        for key in (("strict", "all") if line.strict else ("all",)):
            for acc, events in zip(by_folder[key][line.folder], (a, b, pair), strict=True):
                acc.update(events)
    report = dict(primary="strict/paired/delta_pp/ger")
    for key, data in by_folder.items():
        folders = [data[k] for k in sorted(data)]
        totals = counters()
        for folder in folders:
            for acc, events in zip(totals, folder, strict=True):
                acc.update(events)
        report[key] = dict(summary(*totals), folders=[summary(*f) for f in folders], bootstrap=intervals(folders))
    return report
