"""One-use offline test of ordered, positioned word recognition on invented print."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import random
import re
import unicodedata
from xml.sax.saxutils import escape

# Each column pair changes a single visible code point. The surrounding words
# are constructed independently and stay fixed between variants.
CHANGES = {
    "bengali_letter": "ধান/দান কাল/খাল গান/মান জল/বল কানা/খানা চাল/তাল কমল/অমল রাত/ভাত",
    "bengali_sign": "দিন/দীন ফুল/ফেল কলি/কলী মেলা/মালা রাত/রীত তীর/তোর বিল/বেল মাল/মূল",
    "latin_letter": "Lime/Line Desk/Disk Port/Sort Grain/Train Wood/Good Tea/Sea Park/Part Gate/Date",
    "case": "Map/map RICE/RiCE Sun/sun Tin/TiN Room/room Lot/LoT CODE/CODe Box/box",
    "leading_zero": "০৪৭/০৪৯ 012/013 ০৭৫/০১৫ 038/068 ০০৩৪/০০৩৫ 0046/0048 ০৭৯/০৮৯ 091/071",
    "digit_script": "G৩/G3 X0/X০ ৫৪/৫4 23/২3 ০৯৭/০9৭ 071/07১ ০৩/0৩ 45/4৫",
    "punctuation": "Rate:/Rate? P-84/P:84 ১.৪/১,৪ 8%/8! A?/A! ৯:৩০/৯.৩০ 5,02/5.02 X-7/X'7",
    "letter_digit": "H0/HO Pin1/PinI 5D/SD G8/GB A1/Al Z9/Zg C7/CT B2/BZ",
}
ENGLISH = "Unit Batch Depot Route Page Memo Desk Shelf Lot Line Group Field Pack Zone Date Mark".split()
BENGALI = "চালান কপি ঘর নাম তালিকা ফাইল পাতা রং দাগ খাতা নকশা কাজ দল ছাপ ঠিকানা মাপ".split()
DIGITS = "০১২৩৪৫৬৭৮৯"
ALPHABET = set("অআইঈউঊঋএঐওঔকখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহড়ঢ়য়ৎংঃঁািীুূৃেৈোৌ্"
               "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,:!?()-/%#'৳। " + DIGITS)
IDENTITY = ("id", "img", "image_sha256", "width", "height")
FONTS = "fa81bc8cd347eb3f4ad3faa9511c1514ce0a3ddb47e3e3572439c4dbf7896cf2"
MANIFEST = "2416f2a1bca895c5e1e674a67d2dba3767b23bac7bb06a3128b484e35c060c3a"
REFERENCES = "56ca72943a633d8c3a813d07fa44c02891bb397bafd62a8c47b769100b602120"


def require(test, message):
    if not test:
        raise ValueError(message)


def nfc(text):
    return unicodedata.normalize("NFC", text)


def digest(data):
    return sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()


def designs():
    """Cross face, height and contrast in every edit category."""
    rng = random.Random(598121)
    for c, (category, alternatives) in enumerate(CHANGES.items()):
        replacements = alternatives.split()
        rng.shuffle(replacements)
        for profile, edit in enumerate(replacements):
            index = 8 * c + profile
            a, b = nfc(edit).split("/")
            require(sum(x != y for x, y in zip(a, b, strict=True)) == 1, "Expected one substitution")
            left, right = rng.choice(ENGLISH), rng.choice(BENGALI)
            context = [left, right] if (profile + c) % 2 else [right, left]
            pattern = (profile + c) % 4
            if pattern == 1:
                context.append(rng.choice(["নং", "No.", "Set", "পাতা"]))
            if pattern == 2:
                context.extend([left, rng.choice(["কক্ষ", "মূল্য", "দিন", "ফল"])])
            if pattern == 3:
                context.extend([rng.choice(["কাগজ", "খসড়া", "কাজ", "যোগ"]), "Code", "নাম"])
            slot = rng.randrange(len(context) + 1)
            pair = [context[:slot] + [term] + context[slot:] for term in (a, b)]
            require(set(" ".join(sum(pair, []))) <= ALPHABET, "Outside character inventory")
            style = dict(face="Serif" if profile & 1 else "Sans", small=bool(profile & 2),
                         faint=bool(profile & 4), bold=(profile.bit_count() + c) % 2 == 0)
            yield index, category, slot, pair, style, style["bold"]


def glyph(text, face, bold, size):
    """Render through librsvg and its Pango backend. Crop actual alpha, keeping the baseline."""
    import gi
    gi.require_version("Rsvg", "2.0")
    from gi.repository import Rsvg
    from PIL import Image

    font = f"Noto {face} Bengali, Noto {face}"
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="768" height="144">'
           f'<text x="30" y="92" font-family="{font}" font-weight="{700 if bold else 400}" '
           f'font-size="{size}px">{escape(text)}</text></svg>')
    bitmap = Rsvg.Handle.new_from_data(svg.encode()).get_pixbuf()
    mask = Image.frombytes("RGBA", (768, 144), bitmap.get_pixels()).getchannel("A")
    bounds = mask.getbbox()
    require(bounds and min(bounds[0], bounds[1], 768 - bounds[2], 144 - bounds[3]) > 0, "Clipped glyph")
    return mask.crop(bounds), bounds[1] - 92


def render(index, pair, style):
    """Leave all unchanged words and all background pixels at identical coordinates."""
    from PIL import Image, ImageChops

    rng = random.Random(178412 + index)
    size = rng.randint(22, 26) if style["small"] else rng.randint(34, 44)
    words = [[glyph(t, style["face"], style["bold"], size) for t in line] for line in pair]
    top = min(y for line in words for mask, y in line)
    bottom = max(y + mask.height for line in words for mask, y in line)
    x = rng.randint(8, 24)
    slots = []
    for first, second in zip(*words, strict=True):
        slots.append(x)
        x += max(first[0].width, second[0].width) + rng.randint(size // 4, size // 2)
    w, h = x + rng.randint(4, 16), bottom - top + rng.randint(18, 35)
    require(w <= 1440 and h <= 108, "Oversized evidence line")
    baseline = (h - bottom - top) // 2
    paper = rng.randint(231, 250)
    ink = paper - rng.randint(40, 65) if style["faint"] else rng.randint(8, 38)
    noise = bytes(paper + v % 5 - 2 for v in rng.randbytes(w * h))
    bg = Image.frombytes("L", (w, h), noise)
    images = []
    for line in words:
        image = bg.copy()
        boxes = []
        for x, (mask, dy) in zip(slots, line, strict=True):
            y = baseline + dy
            area = x, y, x + mask.width, y + mask.height
            image.paste(ink, area, mask)
            box = ImageChops.difference(bg.crop(area), image.crop(area)).getbbox()
            require(box is not None, "Empty rendered word")
            boxes.append([x + box[0], y + box[1], x + box[2], y + box[3]])
        images.append((image, boxes))
    require(ImageChops.difference(images[0][0], images[1][0]).getbbox(), "Invisible edit")
    return images + [(bg, [])]


def generate():
    font_dir = Path("/usr/share/fonts/truetype/noto")
    paths = [font_dir / f"Noto{face}{lang}-{weight}.ttf" for face in ("Sans", "Serif")
             for lang in ("", "Bengali") for weight in ("Regular", "Bold")]
    require(digest("".join(digest(p.read_bytes()) + "\n" for p in paths).encode()) == FONTS, "Changed fonts")
    cases, pngs = [], {}
    for index, category, slot, pair, style, negative in designs():
        images = render(index, pair, style)
        for variant, (img, boxes) in enumerate(images[:2 + int(negative)]):
            buffer = BytesIO()
            img.save(buffer, format="PNG")
            raw = buffer.getvalue()
            key = digest(raw)
            item = dict(id=key, img=key + ".png", image_sha256=key, width=img.width, height=img.height)
            words = pair[variant] if variant < 2 else []
            gold = dict(item, pair=index, category=category, variant=variant, slot=slot, style=style,
                        label=" ".join(words), blank=not words,
                        words=[dict(text=t, box=b) for t, b in zip(words, boxes, strict=True)])
            cases.append((item, gold))
            pngs[item["img"]] = raw
    random.Random(22101).shuffle(cases)
    require(len(cases) == len(pngs) == 160, "Changed case count or duplicate images")
    require(len({g["label"] for _, g in cases if g["label"]}) == 128, "Repeated positive label")
    return pngs, b"".join(encode(r) for r, _ in cases), b"".join(encode(g) for _, g in cases)


def write(path, raw):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
        handle.write(raw)


def private(stage):
    root = stage.resolve(strict=True)
    require(not stage.is_symlink() and root.is_dir() and root.stat().st_uid == os.getuid()
            and not root.stat().st_mode & 0o077 and not any((p / ".git").exists() for p in (root, *root.parents)),
            "Use an owner-only directory outside Git")


def overlap_lists(refs):
    def ordered(seq):
        return "".join(x + "\n" for x in sorted(seq)).encode()
    return {"labels.sha256": ordered(digest(r["label"].encode()) for r in refs if r["label"]),
            "images.sha256": ordered(r["id"] for r in refs)}


def prepare(stage):
    """Use a new private destination, with only the inputs subdirectory eligible for transfer."""
    pngs, manifest, labels = generate()
    require((digest(manifest), digest(labels)) == (MANIFEST, REFERENCES), "Changed printed test render")
    stage.mkdir(mode=0o700)
    private(stage)
    inputs = stage / "inputs"
    inputs.mkdir(mode=0o700)
    for name, raw in pngs.items():
        write(inputs / name, raw)
    write(inputs / "manifest.jsonl", manifest)
    write(stage / "refs.jsonl", labels)
    for name, raw in overlap_lists([json.loads(line) for line in labels.splitlines()]).items():
        write(stage / name, raw)


def read(path):
    require(not path.is_symlink() and path.is_file(), "Expected a regular evidence file")
    return path.read_bytes()


def check(stage):
    private(stage)
    inputs = stage / "inputs"
    require(not inputs.is_symlink(), "Unexpected input link")
    manifest = read(inputs / "manifest.jsonl")
    labels = read(stage / "refs.jsonl")
    require((digest(manifest), digest(labels)) == (MANIFEST, REFERENCES), "Changed images or labels")
    refs = [json.loads(row) for row in labels.splitlines()]
    require({p.name for p in inputs.iterdir()} == {"manifest.jsonl", *(r["img"] for r in refs)},
            "Unexpected image inventory")
    for row, ref in zip(manifest.splitlines(), refs, strict=True):
        require(json.loads(row) == {k: ref[k] for k in IDENTITY}
                and digest(read(inputs / ref["img"])) == ref["id"] == ref["image_sha256"],
                "Changed image digest or reference pairing")
    for name, raw in overlap_lists(refs).items():
        require(read(stage / name) == raw, "Changed overlap lists")
    return refs


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Repeated JSON key")
    return result


def parse(raw):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_float=Decimal,
                          parse_constant=lambda _: require(False, "Nonfinite JSON number"))
    except InvalidOperation:
        raise ValueError("Invalid JSON number") from None


def probability(value):
    # Check the exact decimal before binary conversion. Reject underflow and
    # rounding that could change the score or move a word into another bin.
    if type(value) not in (int, float, Decimal) or not 0 <= value <= 1:
        return False
    return not isinstance(value, Decimal) or value == Decimal(str(float(value)))


def valid_word(word, width, height):
    if not isinstance(word, dict) or word.keys() != {"text", "box", "score"}:
        return False
    text, box, score = word["text"], word["box"], word["score"]
    return (isinstance(text, str) and len(text) <= 256
            and not any(c.isspace() or unicodedata.category(c).startswith("C") for c in text)
            and probability(score)
            and isinstance(box, list) and len(box) == 4 and all(type(x) is int for x in box)
            and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)


def align(refs, raw):
    """Charge every reference once. Keep orphan records separate from per-image failures."""
    positions = {r["id"]: i for i, r in enumerate(refs)}
    records = defaultdict(list)
    audit = Counter(records=0, malformed_json=0, unknown_id=0, repeated_records=0, out_of_order=0,
                    missing=0, duplicate=0, identity_mismatch=0, malformed=0, error=0, ok=0)
    previous = -1
    for line in raw.splitlines():
        audit["records"] += 1
        try:
            row = parse(line)
        except (ValueError, RecursionError):
            audit["malformed_json"] += 1
            continue
        key = row.get("id") if isinstance(row, dict) else None
        if not isinstance(key, str) or key not in positions:
            audit["unknown_id"] += 1
            continue
        audit["out_of_order"] += int(positions[key] < previous)
        previous = positions[key]
        audit["repeated_records"] += int(bool(records[key]))
        records[key].append(row)

    def status(ref):
        entries = records[ref["id"]]
        if len(entries) != 1:
            return ("duplicate" if entries else "missing"), []
        row = entries[0]
        if any(type(row.get(k)) is not type(ref[k]) or row[k] != ref[k] for k in IDENTITY):
            return "identity_mismatch", []
        if (row.keys() == {*IDENTITY, "error"} and isinstance(row["error"], str) and row["error"].strip()):
            return "error", []
        words = row.get("words")
        if (row.keys() != {*IDENTITY, "words"} or not isinstance(words, list) or len(words) > 256
                or any(not valid_word(w, ref["width"], ref["height"]) for w in words)):
            return "malformed", []
        return "ok", [dict(w, text=nfc(w["text"]), score=float(w["score"])) for w in words]

    aligned = [status(r) for r in refs]
    audit.update(state for state, _ in aligned)
    complete = audit["records"] == audit["ok"] == len(refs) and not audit["out_of_order"]
    return dict(audit, complete=complete), aligned


def iou(a, b):
    def area(box):
        return (box[2] - box[0]) * (box[3] - box[1])
    intersection = math.prod(max(0, min(a[i + 2], b[i + 2]) - max(a[i], b[i])) for i in (0, 1))
    return Fraction(intersection, area(a) + area(b) - intersection)


def match(gold, predictions):
    """Maximum cardinality, then total IoU, then earliest (prediction, reference) pairs."""
    # At most six references per image. A bit mask represents the used references.
    # Keep the negative total overlap to compare the costs lexicographically.
    states = {0: (Fraction(), ())}
    for j, word in enumerate(predictions):
        edges = [(i, iou(ref["box"], word["box"])) for i, ref in enumerate(gold)]
        for used, (cost, pairs) in list(states.items()):
            for i, overlap in edges:
                if used & (1 << i) or 2 * overlap < 1:
                    continue
                key = used | (1 << i)
                candidate = cost - overlap, (*pairs, (j, i))
                if key not in states or candidate < states[key]:
                    states[key] = candidate
    return min(states.values(), key=lambda s: (-len(s[1]), *s))[1]


def digits(text):
    return "".join(c for c in text if c.isdecimal())


def values(text):
    return tuple(int(x) for x in text)


def digit_counts(target, answer):
    want, got = digits(target), digits(answer)
    if not want:
        return Counter(unexpected_digit_words=int(bool(got)))
    same = values(want) == values(got)
    leading = len(want) > 1 and want[0] in "0০"
    return Counter(digit_words=1, digit_exact=int(want == got), digit_value=int(same),
                   digit_script_only=int(same and want != got), leading_words=int(leading),
                   leading_exact=int(leading and want == got), leading_value=int(leading and same),
                   dropped_zero=int(leading and values(got) == values(want[1:])))


def script(text):
    bengali = any("\u0980" <= c <= "\u09ff" for c in text)
    latin = any(c.isalpha() and "LATIN" in unicodedata.name(c, "") for c in text)
    return "mixed" if bengali and latin else "bengali" if bengali else "latin" if latin else "neutral"


def reading(ref, state, words):
    gold = ref["words"]
    pos = not ref["blank"]
    ok = state == "ok"
    pairs = match(gold, words)
    assigned = {i: words[j]["text"] for j, i in pairs}
    hits = [assigned.get(i) == w["text"] for i, w in enumerate(gold)]
    order = [i for j, i in pairs]
    complete = pos and ok and len(pairs) == len(words) == len(gold)
    ordered = complete and order == list(range(len(gold)))
    text_ok = pos and ok and [w["text"] for w in gold] == [w["text"] for w in words]
    joint = ordered and all(hits)
    blank_ok = not pos and ok and not words
    counts = Counter(
        images=1, invalid=int(not ok), positive=int(pos), blank=int(not pos),
        blank_correct=int(blank_ok), blank_regions=int(not pos and bool(words)),
        blank_text=int(not pos and any(w["text"] for w in words)),
        blank_digits=int(not pos and any(digits(w["text"]) for w in words)),
        empty_positive=int(pos and ok and not any(w["text"] for w in words)),
        gold=len(gold), emitted=len(words), located=len(pairs), localized_exact=sum(hits),
        missed=len(gold) - len(pairs), extra=len(words) - len(pairs), wrong=len(pairs) - sum(hits),
        empty_regions=sum(not w["text"] for w in words),
        line_text=int(text_ok), line_located=int(complete), line_ordered=int(ordered),
        order_errors=int(complete and not ordered), line_joint=int(joint),
        inversions=sum(a > b for k, a in enumerate(order) for b in order[k + 1:]),
        iou_sum=sum(float(iou(gold[i]["box"], words[j]["box"])) for j, i in pairs))
    for i, item in enumerate(gold):
        counts.update(digit_counts(item["text"], assigned.get(i, "")))
    matched = {j: i for j, i in pairs}
    counts["extra_digits"] = sum(j not in matched and bool(digits(w["text"])) for j, w in enumerate(words))
    confidence = [(w["score"], hits[matched[j]] if j in matched else None) for j, w in enumerate(words)]
    scripts = [(script(w["text"]), i in assigned, hits[i]) for i, w in enumerate(gold)]
    return dict(counts=counts, confidence=confidence, scripts=scripts, assigned=assigned, hits=hits)


def ratio(a, b):
    return a / b if b else None


def summary(c):
    rates = dict(joint_line_rate=ratio(c["line_joint"], c["positive"]),
                 text_line_rate=ratio(c["line_text"], c["positive"]),
                 abstention=ratio(c["blank_correct"], c["blank"]),
                 digit_errors=c["digit_words"] - c["digit_exact"],
                 value_errors=c["digit_words"] - c["digit_value"],
                 matched_mean_iou=ratio(c["iou_sum"], c["located"]))
    for name, value in (("location", c["located"]), ("joint", c["localized_exact"])):
        rates[name + "_precision"] = ratio(value, c["emitted"])
        rates[name + "_recall"] = ratio(value, c["gold"])
        rates[name + "_f1"] = ratio(2 * value, c["gold"] + c["emitted"])
    return dict(c, **rates)


BINS = (0, .01, .1, .25, .5, .75, .9, .99, 1)


def calibration(values):
    """Score against correctness conditional on matching. Extras have no reference crop."""
    bins = []
    gap = 0
    valid = [(p, y) for p, y in values if y is not None]
    for lo, hi in zip(BINS, BINS[1:]):
        cases = [(p, y) for p, y in values if lo <= p and (p < hi or hi == 1)]
        matched = [(p, y) for p, y in cases if y is not None]
        n = len(matched)
        correct = sum(y for p, y in matched)
        predicted = math.fsum(p for p, y in matched)
        gap += abs(predicted - correct)
        bins.append(dict(lo=lo, hi=hi, matched=n, wrong=n - correct, extra=len(cases) - n,
                         mean_score=ratio(predicted, n), accuracy=ratio(correct, n)))
    wrong = [p for p, y in valid if not y]
    return dict(matched=len(valid), wrong=len(wrong), extras=len(values) - len(valid),
                wrong_score_mean=ratio(math.fsum(wrong), len(wrong)), wrong_score_max=max(wrong, default=None),
                brier=ratio(math.fsum((p - y) ** 2 for p, y in valid), len(valid)),
                ece=ratio(gap, len(valid)), bins=bins)


def edits(refs, results):
    groups = defaultdict(dict)
    for ref, row in zip(refs, results, strict=True):
        groups[ref["pair"]][ref["variant"]] = (ref, row)
    totals, outcomes = defaultdict(Counter), {}
    for key, observations in sorted(groups.items()):
        (first, a), (_, b) = observations[0], observations[1]
        index = first["slot"]
        x, y = (r["assigned"].get(index) for r in (a, b))
        observed = bool(x and y)
        exact = a["hits"][index] and b["hits"][index]
        joint = a["counts"]["line_joint"] and b["counts"]["line_joint"]
        unchanged = all(h for row in (a, b) for i, h in enumerate(row["hits"]) if i != index)
        blank = observations.get(2)
        event = dict(pairs=1, target_both_localized=int(x is not None and y is not None),
                     target_both_read=int(observed), target_same=int(observed and x == y),
                     target_changed=int(observed and x != y), target_both_correct=int(exact),
                     context_correct=int(unchanged), both_joint=joint, with_blank=int(bool(blank)),
                     both_joint_and_blank=int(bool(blank and joint and blank[1]["counts"]["blank_correct"])))
        for category in ("all", first["category"]):
            totals[category].update(event)
        outcomes[key] = event
    return dict(totals), outcomes


def evaluate(refs, raw):
    audit, aligned = align(refs, raw)
    results, scores = [], []
    groups, scripts = defaultdict(Counter), defaultdict(Counter)
    for ref, (status, predictions) in zip(refs, aligned, strict=True):
        row = reading(ref, status, predictions)
        results.append(row)
        scores.extend(row["confidence"])
        for name, located, correct in row["scripts"]:
            scripts[name].update(gold=1, located=int(located), localized_exact=int(correct))
        style = ref["style"]
        weight = "bold" if style["bold"] else "regular_weight"
        for group in ("all", "blank" if ref["blank"] else "positive", ref["category"], style["face"],
                      "small" if style["small"] else "regular_size", "faint" if style["faint"] else "clear",
                      weight):
            groups[group].update(row["counts"])
        # The 32 blank controls accompany bold lines only. Compare positive
        # precision and F1 on text-bearing lines for both weights.
        if not ref["blank"]:
            groups["positive_" + weight].update(row["counts"])
    changed, outcomes = edits(refs, results)
    report = dict(audit=audit, metrics={k: summary(v) for k, v in groups.items()},
                  scripts=dict(scripts), calibration=calibration(scores), edits=changed)
    return report, (results, outcomes)


def effect(pairs):
    """Resample the complete edited-line pairs to preserve dependence."""
    clusters = defaultdict(Counter)
    totals = Counter(n=0, primary=0, control=0, gained=0, lost=0)
    for group, primary, control in pairs:
        totals.update(n=1, primary=primary, control=control, gained=int(primary > control), lost=int(primary < control))
        clusters[group].update(n=1, delta=primary - control)
    # A cluster can contribute different numbers of words. Resample its denominator too.
    rng = random.Random(9180)
    pool = [clusters[k] for k in sorted(clusters)]
    draws = []
    for _ in range(2000):
        sample = rng.choices(pool, k=len(pool))
        draws.append(100 * sum(x["delta"] for x in sample) / sum(x["n"] for x in sample))
    draws.sort()
    return dict(totals, groups=len(pool), delta_pp=100 * (totals["primary"] - totals["control"]) / totals["n"],
                interval95_pp=[draws[50], draws[-51]])


def compare(refs, first, second):
    a, edits_a = first
    b, edits_b = second
    output = {}
    for metric in ("line_joint", "line_text", "line_ordered", "blank_correct"):
        output[metric] = effect((ref["pair"], x["counts"][metric], y["counts"][metric])
                                for ref, x, y in zip(refs, a, b, strict=True)
                                if ref["blank"] == (metric == "blank_correct"))
    for metric in ("target_both_correct", "both_joint"):
        output[metric] = effect((k, edits_a[k][metric], edits_b[k][metric]) for k in edits_a)
    output["localized_exact"] = effect((ref["pair"], u, v) for ref, x, y in zip(refs, a, b, strict=True)
                                       for u, v in zip(x["hits"], y["hits"], strict=True))
    return output


def protocol(models):
    require(isinstance(models, list) and 1 <= len(models) <= 2, "Supply one primary and at most one control")
    for tag, sha in models:
        require(re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", tag)
                and re.fullmatch("[a-f0-9]{64}", sha), "Invalid tag or model digest")
    require(len(set(tag for tag, sha in models)) == len(set(sha for tag, sha in models)) == len(models),
            "Expected distinct model tags and digests")
    return dict(models=models, score_kind="ctc", script_sha256=digest(read(Path(__file__))),
                input_sha256=MANIFEST, references_sha256=REFERENCES)


def lock(stage, models):
    check(stage)
    payload = encode(dict(protocol(models), created=datetime.now(timezone.utc).isoformat()))
    write(stage / "lock.json", payload)
    return digest(payload)


def score(stage, runs, lock_sha):
    refs = check(stage)
    private(runs)
    raw = read(stage / "lock.json")
    require(digest(raw) == lock_sha, "Wrong lock digest")
    frozen = parse(raw)
    models = frozen["models"]
    require(frozen == dict(protocol(models), created=frozen["created"]), "Changed protocol or models")
    require({p.name for p in runs.iterdir() if p.is_dir()} == {t for t, _ in models},
            "Run directories must match the lock")
    evidence, predictions = {}, {}
    for tag, model_sha in models:
        directory = runs / tag
        require(not directory.is_symlink(), "Unexpected run link")
        raw = read(directory / "predictions.jsonl")
        summary_raw = read(directory / "summary.json")
        info = parse(summary_raw)
        required = dict(tag=tag, model_sha256=model_sha, score_kind="ctc", input_sha256=MANIFEST,
                        predictions_sha256=digest(raw))
        require(isinstance(info, dict) and all(info.get(k) == v for k, v in required.items()),
                "Mismatched run identity, input, scoring convention or predictions")
        predictions[tag] = raw
        evidence[tag] = dict(required, summary_sha256=digest(summary_raw))
    # Commit the exact submission bytes before interpreting any answers. An
    # identical replay is allowed. A second set of predictions is not.
    path = stage / "receipt.json"
    receipt = encode(dict(lock_sha256=lock_sha, runs=evidence))
    if path.exists():
        require(read(path) == receipt, "Different submission already scored")
    else:
        write(path, receipt)
    reports, individual = {}, []
    for tag, raw in predictions.items():
        reports[tag], rows = evaluate(refs, raw)
        individual.append(rows)
    result = dict(protocol=frozen, receipt_sha256=digest(receipt), evidence=evidence, runs=reports,
                  complete=all(r["audit"]["complete"] for r in reports.values()))
    if len(models) == 2:
        result["paired"] = dict(primary=models[0][0], control=models[1][0], metrics=compare(refs, *individual))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "check", "lock", "score"):
        cmd = commands.add_parser(action)
        cmd.add_argument("stage", type=Path)
        if action == "lock":
            cmd.add_argument("--model", nargs=2, required=True, action="append", metavar=("TAG", "SHA256"))
        if action == "score":
            cmd.add_argument("runs", type=Path)
            cmd.add_argument("--lock-sha", required=True)
    args = parser.parse_args()
    if args.action == "score":
        result = score(args.stage, args.runs, args.lock_sha)
    elif args.action == "lock":
        result = dict(lock_sha256=lock(args.stage, args.model))
    else:
        if args.action == "prepare":
            prepare(args.stage)
        refs = check(args.stage)
        result = dict(input_sha256=MANIFEST, references_sha256=REFERENCES, images=len(refs),
                      blanks=sum(r["blank"] for r in refs), words=sum(len(r["words"]) for r in refs))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
