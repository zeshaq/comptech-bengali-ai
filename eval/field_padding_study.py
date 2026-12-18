"""Replay the fixed 2×2 hand50 development experiment. Aggregate output only."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re

if __package__:
    from . import hand_route_study as old
else:
    import hand_route_study as old

m = old.metrics
check = old.check
MODES = ("full_white", "full_border", "ink_white", "ink_border")
FILES = ["summary.json", "geometry.jsonl", *(f"{mode}-{arm}.jsonl" for mode in MODES for arm in m.ARMS)]
RUNNER = "1a03f04406240208a8b3212cd41a8c1399b299380d332596533be254b11d78f1"
PIN = "c655038109630b687a92983c0d4f1cc6543838fd55a804cd73c84b402bb7a78d"
FIT = "8b8be972ccd01b7967dcdc5b41e2bc6be65614ae245cd96c6ca5d37f306d79b3"
# SHA-256 of the nine {tag: host} digest dictionaries in the archived hand50 score, sorted keys.
ARCHIVE = "7d75ffa8e2494d2b6114ba7acf49db0de7f6102b59c8092fbe00169f0f8c2b4a"
LOADER = "0d352f32919498923c8713f619adcb360b92bbf24852a5324bdd25b1e3b0c597"
POLICY = "668dc8bf8a01520d69502f3c9c843e2b1554fdf8d56518f1065b0f80f2ee5503"


def archive(lab):
    """Use the sealed metadata and the authenticated earlier files. No weights or model calls."""
    for path, pin in ((old.CODE/"field_padding.py", RUNNER), (old.CODE/"read_hand.py", LOADER),
                      (old.CODE/"route_read.py", old.LOADER), (Path(m.__file__), POLICY),
                      (lab/"hand50/models.lock", PIN), (lab/"hand46/models.lock", old.READER)):
        check(old.digest(path) == pin, "Changed source or model lock")
    models = old.parse(lab/"hand50/models.lock")
    readers = old.parse(lab/"hand46/models.lock")["models"]
    root = lab/"hand50/reads"
    receipts = {tag: old.verify(root, tag, dict(summary="summary.json", predictions="predictions.jsonl"))
                for tag in old.TAGS}
    pin = sha256(json.dumps(receipts, sort_keys=True).encode()).hexdigest()
    check(pin == ARCHIVE and models["inputs"] == m.panel.INPUTS and models["reader"] == old.READER,
          "Unexpected hand50 archive")
    after = max(datetime.fromisoformat(old.parse(root/tag/"summary.json")["start"]).timestamp()
                + sum(old.parse(root/tag/"summary.json")["batch_seconds"]) for tag in receipts)
    return models, readers, receipts, after


def validate_geometry(item, row):
    w, h = item["width"], item["height"]
    names = {"border", "high", "low", "detected", "weak", "discarded", "cropped_pixels", "weak_discarded"}
    check(set(row) == names | {"id", "box", "layout", "reason", "signal", "touches_border"}
          and row["id"] == item["id"] and all(type(row[k]) is int and row[k] >= 0 for k in names)
          and 3 <= row["low"] <= row["high"] and row["high"] >= 6 and row["border"] <= 255
          and row["detected"] <= row["weak"] <= w*h and row["discarded"] == 0
          and row["weak_discarded"] <= min(row["cropped_pixels"], row["weak"]-row["detected"])
          and type(row["signal"]) is type(row["touches_border"]) is bool, "Unusable geometry")
    box, reason = row["box"], row["reason"]
    if box is not None:
        l, t, r, b = box
        check(all(type(i) is int for i in box) and 0 <= l < r <= w and 0 <= t < b <= h
              and 0 < row["detected"] <= (r-l)*(b-t)
              and row["touches_border"] == (l == 0 or t == 0 or r == w or b == h), "Invalid ink extent")
    else:
        check(not row["detected"] and not row["touches_border"], "Missing ink extent")
    if not row["signal"]:
        check(reason == "no_signal", "Unexpected zoom")
    else:
        check(box is not None and row["detected"] >= 3 and r-l >= 2 and b-t >= 2,
              "Signal lacks local support")
        if row["touches_border"]:
            check(reason == "source_border", "Missing edge fallback")
        else:
            check(reason in ("ink", "resize_failure", "unsafe"), "Invalid zoom reason")
    if reason == "ink":
        rw = min(w*264//(r-l), w*32//(b-t))
        rh = min(h*264//(r-l), h*32//(b-t))
        x, y = (288*w-(l+r)*rw)//(2*w), (48*h-(t+b)*rh)//(2*h)
    else:
        scale = min(288/w, 48/h)
        rw, rh = max(1, round(w*scale)), max(1, round(h*scale))
        x, y = (288-rw)//2, (48-rh)//2
    check(row["layout"] == [rw, rh, x, y] and all(type(v) is int for v in row["layout"])
          and min(rw, rh) >= 1, "Changed resize or centering")
    if box is not None:
        check(0 <= l*rw+x*w and r*rw+x*w <= 288*w and 0 <= t*rh+y*h and b*rh+y*h <= 48*h,
              "Detected extent intersects a cropped edge")
    kept_w = min(w, (288-x)*w//rw) - max(0, math.ceil(-x*w/rw))
    kept_h = min(h, (48-y)*h//rh) - max(0, math.ceil(-y*h/rh))
    check(row["cropped_pixels"] == w*h-kept_w*kept_h, "Inconsistent paper crop")


def geometry(path, items, refs):
    total, kinds, views = Counter(), defaultdict(Counter), defaultdict(Counter)
    rows = [json.loads(line, object_pairs_hook=m.unique) for line in path.read_bytes().splitlines()]
    for item, ref, row in zip(items, refs, rows, strict=True):
        validate_geometry(item, row)
        counts = dict(n=1, border_contact=int(row["touches_border"]), weak_discard=int(row["weak_discarded"] > 0),
                      weak_discarded_pixels=row["weak_discarded"], discarded_pixels=row["discarded"],
                      cropped=int(row["cropped_pixels"] > 0), cropped_pixels=row["cropped_pixels"])
        for key in ("ink", "source_border", "no_signal", "resize_failure", "unsafe"):
            counts[key] = int(row["reason"] == key)
        for part in (total, kinds[ref["kind"]], views[ref["view"]]):
            part.update(counts)
    return dict(all=total, by_kind=dict(kinds), by_view=dict(views))


def verify_run(root, seed, models, readers, receipts, after):
    tag = str(seed)
    host = old.verify(root, tag, {name: name for name in FILES})
    meta = old.parse(root/tag/"summary.json")
    reader_tag = "varied-"+tag
    required = dict(seed=seed, source=RUNNER, lock=PIN, inputs=m.panel.INPUTS, reader=old.READER,
                    reader_tag=reader_tag, reader_pins=readers[reader_tag], env=models["env"],
                    pins={a: models["models"][f"{a}-{seed}"] for a in m.ARMS}, loader=LOADER,
                    n=3444, batch=128, pillow="11.0.0", geometry=host["geometry.jsonl"])
    runs = meta["runs"]
    check(all(meta[k] == v for k, v in required.items()) and set(runs) == set(MODES)
          and runs["full_white"]["fitted"] == FIT and old.positive(meta["load_seconds"])
          and old.positive(meta["preparation_seconds"]) and re.fullmatch(r"\d+\.\d+\.\d+", meta["numpy"]),
          "Different runtime, control pixels, input or model identity")
    for mode in MODES:
        record = runs[mode]
        times = record["batch_seconds"]
        stamp = datetime.fromisoformat(record["start"])
        check(stamp.tzinfo == timezone.utc and stamp.timestamp() > after and len(times) == 27
              and all(old.positive(t) for t in times) and 0 < record["peak_allocated"] <= record["peak_reserved"]
              and re.fullmatch("[a-f0-9]{64}", record["fitted"])
              and record["predictions"] == {a: host[f"{mode}-{a}.jsonl"] for a in m.ARMS},
              "Unmatched inference order, times, arrays or files")
        after = stamp.timestamp()+math.fsum(times)
    for a in m.ARMS:
        check(host[f"full_white-{a}.jsonl"] == receipts[f"{a}-{seed}"]["predictions"],
              "Original CTC or classifier byte replay failed")
    return dict(host=host, runs=runs, preparation_seconds=meta["preparation_seconds"],
                load_seconds=meta["load_seconds"], numpy=meta["numpy"]), after


def read(lab, items, refs):
    models, readers, receipts, after = archive(lab)
    root = lab/"hand55/reads"
    records = {}
    streams = {mode: {a: {} for a in m.ARMS} for mode in MODES}
    for seed in m.SEEDS:
        meta, after = verify_run(root, seed, models, readers, receipts, after)
        records[seed] = meta
        for mode in MODES:
            for a in m.ARMS:
                key = f"{mode}-{a}.jsonl"
                rows = m.read(items, root/str(seed)/key, meta["host"][key])
                streams[mode][a][seed] = rows
                first = streams[mode][m.ARMS[0]][seed]
                check(all(x[:2] == y[:2] for x, y in zip(first, rows, strict=True)), "Reader changed across gates")
    check(len({(v["numpy"], v["host"]["geometry.jsonl"]) for v in records.values()}) == 1
          and all(len({v["runs"][mode]["fitted"] for v in records.values()}) == 1 for mode in MODES),
          "Different CPU preparation across seeds")
    audit = geometry(root/str(m.SEEDS[0])/"geometry.jsonl", items, refs)
    return records, audit, streams


# Include the originally implicated seed separately, without dropping any of the others.
EXTRA = {"blank_1218": ("blank_leak_1218", "blank_n_1218"),
         **{v+"_exact": (v+"_correct", v+"_n") for v in m.panel.VIEWS},
         **{k+"_leak": (k+"_leaked", k+"_n") for k in m.panel.KINDS if k != "mixed"}}
RATES = m.RATES | m.GROUP_RATES | EXTRA
CONTRASTS = (("full_border", "full_white"), ("ink_white", "full_white"),
             ("ink_border", "ink_white"), ("ink_border", "full_border"), ("ink_border", "full_white"))


def state(refs, rows, cutoff, draws):
    report, sheets, accepted = m.policy(refs, rows, cutoff)
    samples = m.resample(sheets, draws)
    events = {num: set() for num, _ in RATES.values()}
    texts = []
    for seed in m.SEEDS:
        groups = defaultdict(Counter)
        for ref, (text, _, _) in zip(refs, rows[seed], strict=True):
            i = len(texts)
            texts.append(text)
            delivered = accepted[i]
            kind, view = ref["kind"], ref["view"]
            group = groups[ref["group"]]
            sheet = sheets[ref["sheet"]]
            if delivered:
                events["accepted"].add(i)
            if kind == "digits":
                exact = delivered and text == ref["label"]
                group["correct"] += int(exact)
                if delivered:
                    events["accepted_exact" if exact else "accepted_wrong"].add(i)
                if exact:
                    events[view+"_correct"].add(i)
                sheet[view+"_correct"] += int(exact)
                sheet[view+"_n"] += 1
            else:
                if delivered:
                    events["leaked"].add(i)
                    events[kind+"_leaked"].add(i)
                    group["leaked"] += 1
                if kind != "mixed":  # mixed already counted in policy()
                    sheet[kind+"_leaked"] += delivered
                    sheet[kind+"_n"] += 1
                if kind == "blank" and seed == 1218:
                    sheet["blank_n_1218"] += 1
                    sheet["blank_leak_1218"] += delivered
                    if delivered:
                        events["blank_leak_1218"].add(i)
        for group, scores in groups.items():
            positive, negative = scores["correct"] == 3, scores["leaked"] == 0
            for key, value in (("joint", positive and negative), ("positive_all_exact", positive),
                               ("negative_all_referred", negative)):
                if value:
                    events[key].add((seed, group))

    for num, den in EXTRA.values():
        for key in (num, den):
            vals = [sheets[k][key] for k in sorted(sheets)]
            if max(vals) == min(vals):
                samples[key] = [sum(vals)]*(1+len(draws))
            else:
                samples[key] = [sum(vals)] + [sum(map(vals.__getitem__, draw)) for draw in draws]
    check(all(len(v) == samples[k][0] for k, v in events.items()), "Different paired numerators")
    report["slices"] = m.rates({k: samples[k][0] for pair in EXTRA.values() for k in pair}, EXTRA)
    return report, (samples, events, texts)


def difference(before, after):
    base, previous, left = before
    current, following, right = after
    result = {}
    for key, (num, den) in RATES.items():
        change = m.delta(base, current, num, den)
        if key != "precision":
            change.update(gained=len(following[num]-previous[num]), lost=len(previous[num]-following[num]))
        result[key] = change
    changed = {i for i, (x, y) in enumerate(zip(left, right, strict=True)) if x != y}
    result["changed_hyp"] = len(changed)
    result["changed_when_both_delivered"] = len(changed & previous["accepted"] & following["accepted"])
    return result


def interaction(states, num, den):
    """Border effect under the ink fit minus border effect under original geometry, on the same draw."""
    values = [states[k][0] for k in MODES]
    order = [(s[num], s[den]) for s in values]

    def one(i):
        (a, b), (c, d), (e, f), (g, h) = [(x[i], y[i]) for x, y in order]
        result = (g*f-e*h)*b*d - (c*b-a*d)*h*f
        bottom = b*d*f*h
        return 100*result/bottom if bottom else None

    draws = len(order[0][0])-1
    sample = sorted(x for i in range(1, draws+1) if (x := one(i)) is not None)
    n = len(sample)
    bounds = [sample[(n-1)//40], sample[(39*n-1)//40]] if n else None
    return dict(delta_pp=one(0), paired_95_pp=bounds, undefined_draws=draws-n)


def compare(refs, streams, draws):
    policies = [("raw", m.ARMS[0], None)]
    policies += [(a+"_"+cut, a, Decimal(cut)) for a in m.ARMS for cut in m.CUTS]
    results = {}
    for name, arm, cutoff in policies:
        modes, states = {}, {}
        for mode in MODES:
            modes[mode], states[mode] = state(refs, streams[mode][arm], cutoff, draws)
        contrasts = {new+"_minus_"+old_mode: difference(states[old_mode], states[new])
                     for new, old_mode in CONTRASTS}
        cross = {k: interaction(states, x, y) for k, (x, y) in RATES.items()}
        results[name] = dict(modes=modes, contrasts=contrasts, interaction=cross)
    return results


def score(lab):
    items, refs = m.panel.load(lab/"hand50-dev")
    records, audit, streams = read(lab, items, refs)
    n = len({r["sheet"] for r in refs})
    check(n == 41 and len(refs) == 3444, "Different development panel")
    rng = random.Random(1217)
    draws = [rng.choices(range(n), k=n) for _ in range(m.DRAWS)]
    results = compare(refs, streams, draws)
    raw = results["raw"]["contrasts"]
    return dict(runner=RUNNER, scorer=old.digest(Path(__file__)), models=PIN, reader=old.READER,
                inputs=m.panel.INPUTS, references=m.panel.REFERENCES, control_archive=ARCHIVE,
                control_files_identical=9, sheets=n, paired_draws=m.DRAWS, geometry=audit,
                reads=records, policies=results, primary=dict(
                    raw_blank_1218_full_border_minus_full_white=raw["full_border_minus_full_white"]["blank_1218"],
                    raw_small_exact_ink_white_minus_full_white=raw["ink_white_minus_full_white"]["small_exact"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("lab", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.lab), sort_keys=True, indent=2, allow_nan=False))
