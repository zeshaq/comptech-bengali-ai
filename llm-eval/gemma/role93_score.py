"""Replay sealed study 93 answers, score exact typed spans and resample disjoint wording blocks."""
import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path

import numpy as np

import role93_data as data
import role93_model as model
from role93_data import check, encode, FIELDS, MAPPING


def confirm(root, train, panel, lock, answers):
    """Replay anonymous probabilities and choices byte-for-byte before reading references."""
    for folder in (root, root/"panel", root/"blind"):
        data.private(folder)
    info = data.receipt(root/"blind/summary.json", answers)
    design = data.receipt(root/"panel/summary.json", panel)
    roster = data.receipt(root/"models.lock", lock)
    check(info["sources"] == model.sources() and info["models"] == lock and roster["train"] == train
          and info["inputs"] == design["files"]["inputs.jsonl"] and info["n"] == 512
          and {p.name for p in (root/"blind").iterdir()} == {"summary.json", "decisions.jsonl"},
          "Different models, scripts or anonymous manifest")
    nets, alphabet = model.lock(root, train, roster["receipts"], lock)
    pages = data.blind(root/"panel/inputs.jsonl", info["inputs"])
    predictions = data.lines(root/"blind/decisions.jsonl", info["answers"])
    check(encode(predictions) == encode(model.predict(pages, nets, alphabet)), "Different probabilities or votes")
    corpus = data.receipt(root/"train/summary.json", train)
    for split, meta, pin in (("train", corpus, train), ("panel", design, panel)):
        check(data.stage(split, meta["grammar"], root/split, True) == pin, "Different author material")
    rows = data.lines(root/"panel/refs.jsonl", design["files"]["refs.jsonl"])
    terms = data.lines(root/"train/terms.jsonl", corpus["files"]["terms.jsonl"])
    keys = {(k, label) for k, label, _, _ in terms}
    check(alphabet == model.table(terms)[0], "Alphabet drift")
    fits = {}
    for tag, pin in zip(model.TAGS, roster["receipts"], strict=True):
        s = data.receipt(root/tag/"summary.json", pin)
        fits[tag] = {k: s[k] for k in ("initial", "final", "weights", "order", "parameters", "seconds", "steps")}
    return pages, rows, predictions, keys, alphabet, dict(fits=fits, train=train, panel=panel, models=lock,
           receipts=roster["receipts"], readers=roster["tags"], inference=info, observations=answers)


def detail(row, answers, key):
    bound = data.syntax.bind(row["text"], answers)
    result = {}
    for field in FIELDS:
        target = key["answers"][field]
        expected = None if target is None else target["line"]
        line = answers[MAPPING[field]]
        held = bound[MAPPING[field]]
        if held is not None:
            text = row["text"].split("\n")[line-1]
            held = dict(held, literal=text[held["start"]:held["end"]])
        correct = line == expected and held == target
        support = expected is not None
        result[field] = Counter(n=1, exact=int(correct), supported=int(support),
                                selected=int(line is not None), supported_hit=int(correct and support),
                                omitted=int(support and line is None),
                                wrong_line=int(support and line is not None and not correct),
                                withheld=int(not support), false=int(not support and line is not None))
    return result


def outcome(case):
    if case.startswith("absent"):
        return "absence"
    if case in ("conflict", "duplicate"):
        return case
    return "unique"


def intervals(table, selected=None):
    blocks = range(16) if selected is None else sorted(selected)
    if not blocks:
        return None
    values = np.array([[table[b][arm] for arm in model.ARMS] for b in blocks], dtype=np.int64)
    check(values.shape == (len(blocks), 2) and values.min() >= 0 and values.max() <= 96,
          "Block count outside design")
    changes = values[:, 1]-values[:, 0]
    rng = np.random.Generator(np.random.PCG64(9301))
    picks = rng.integers(len(blocks), size=(5000, len(blocks)))
    samples = changes[picks].sum(axis=1) * (100/(len(blocks)*96))
    return dict(blocks=len(blocks), n=len(blocks)*96, before=int(values[:, 0].sum()),
                after=int(values[:, 1].sum()), delta=int(changes.sum()),
                delta_pp=int(changes.sum())*100/(len(blocks)*96),
                interval_pp=np.percentile(samples, (2.5, 97.5), method="linear").tolist(),
                up=int((changes > 0).sum()), down=int((changes < 0).sum()), tied=int((changes == 0).sum()))


def score(pages, keys, predictions, training, alphabet):
    check(len(pages) == len(keys) == len(predictions) == 512, "Missing observations")
    methods = {arm: defaultdict(Counter) for arm in model.READERS}
    paired, by_block = defaultdict(Counter), defaultdict(Counter)
    labels, shared, touched, unseen, affected = {}, set(), set(), set(), set()
    overlap, reversed_pairs, families = Counter(), {}, defaultdict(Counter)
    for row, ref, pred in zip(pages, keys, predictions, strict=True):
        check(row["id"] == ref["id"] == pred["id"] and set(pred["answers"]) == set(methods),
              "Different prediction identity or reader set")
        block = ref["block"]
        candidates = model.base.candidates(row["text"])
        for i, ((line, key, a, b), occ) in enumerate(zip(candidates, ref["occurrences"], strict=True)):
            label = key[1]
            check((line, FIELDS[key[0]], a, b) == (occ["line"], occ["field"], occ["start"], occ["end"]),
                  "Unbound typed occurrence")
            if key in training:
                shared.add(key)
                touched.add(block)
                overlap["shared_occurrences"] += 1
            missing = set(label)-set(alphabet)
            unseen.update(missing)
            if missing:
                affected.add(block)
            overlap["unknown_occurrences"] += bool(missing)
            bits = tuple(pred["probabilities"][tag][i] for tag in model.TAGS)
            check(labels.setdefault(key, (block, occ["form"], bits)) == (block, occ["form"], bits),
                  "Identical candidate moved between blocks or scores changed with order")
        slot = (block, ref["direction"], ref["trial"])
        pair = reversed_pairs.setdefault(slot, {})
        check(ref["reverse"] not in pair, "Repeated ordering")
        pair[ref["reverse"]] = row, ref, pred
        outcomes = {}
        for name, answers in pred["answers"].items():
            values = outcomes[name] = detail(row, answers, ref)
            stats = methods[name]
            passed = all(c["exact"] for c in values.values())
            stats["all"].update(pages=1, complete_pages=int(passed))
            for field, counts in values.items():
                case = ref["cases"][field]
                for scope in ("all", "field/"+field, "case/"+case, "status/"+outcome(case)):
                    stats[scope].update(counts)
                by_block[block][name] += counts["exact"]
                families[block, field][name] += counts["exact"]
        for field in FIELDS:
            left, right = [outcomes[arm][field] for arm in model.ARMS]
            k = ref["cases"][field]
            gain, loss = right["exact"] > left["exact"], left["exact"] > right["exact"]
            for scope in ("all", "field/"+field, "case/"+k, "status/"+outcome(k)):
                paired[scope].update(n=1, gained=int(gain), lost=int(loss),
                                     fixed_false=int(left["false"] > right["false"]),
                                     new_false=int(right["false"] > left["false"]))
    check(len(labels) == 384 and len(by_block) == 16 and len(families) == 48
          and len(reversed_pairs) == 256, "Lost wording or source groups")
    for pair in reversed_pairs.values():
        (row, u, left), (other, v, right) = pair[False], pair[True]
        check(row["text"].splitlines() == other["text"].splitlines()[::-1] and u["cases"] == v["cases"],
              "Wrong reverse pairing")
        for name in methods:
            for field in data.syntax.FIELDS:
                a, b = (p["answers"][name][field] for p in (left, right))
                methods[name]["all"]["reversal_consistent"] += int((None if a is None else 9-a) == b)
    for name, scopes in methods.items():
        c = scopes["all"]
        c["complete_blocks"] = sum(b[name] == 96 for b in by_block.values())
        c["complete_field_blocks"] = sum(b[name] == 32 for b in families.values())
        check(c["n"] == 1536 and c["supported"] == c["withheld"] == 768 and c["pages"] == 512
              and c["exact"] == c["supported_hit"] + c["withheld"] - c["false"]
              and c["supported"] == c["supported_hit"] + c["wrong_line"] + c["omitted"]
              and c["reversal_consistent"] == 768 and c["exact"] == sum(b[name] for b in by_block.values()),
              "Wrong denominator or non-invariant choice")
        for key, expected in (("absence", 384), ("conflict", 192), ("duplicate", 192)):
            check(scopes["status/"+key]["withheld"] == expected, "Wrong abstention mix")
    primary = intervals(by_block)
    direct, separate = (methods[arm] for arm in model.ARMS)
    seeds = {str(s): methods[f"separate-{s}"]["all"]["exact"]-methods[f"direct-{s}"]["all"]["exact"]
             for s in model.base.SEEDS}
    check(primary["delta"] == paired["all"]["gained"] - paired["all"]["lost"], "Paired delta mismatch")
    tests = dict(lower=primary["interval_pp"][0] > 0, seeds=min(seeds.values()) > 0,
                 support=separate["all"]["supported_hit"] >= direct["all"]["supported_hit"],
                 pages=separate["all"]["complete_pages"] >= direct["all"]["complete_pages"])
    for status in ("absence", "conflict", "duplicate"):
        tests[status] = separate["status/"+status]["false"] <= direct["status/"+status]["false"]
    overlap.update(shared_typed=len(shared), touched_blocks=len(touched), typed=len(labels),
                   unknown_blocks=len(affected),
                   unknown_characters=len(unseen), unknown_labels=sum(bool(set(k[1])-set(alphabet)) for k in labels))
    return dict(primary=primary, paired=paired, seed_deltas=seeds, methods=methods,
                overlap=overlap, sensitivity=intervals(by_block, set(by_block)-touched),
                checks=tests, advance=all(tests.values()))


def run(root, train, panel, lock, answers, out, code):
    data.private(root)
    data.private(out.parent)
    check(not os.path.lexists(out) and data.fingerprint(Path(__file__)) == code, "Changed scorer or output")
    pages, refs, choices, terms, alphabet, provenance = confirm(root, train, panel, lock, answers)
    metrics = score(pages, refs, choices, terms, alphabet)
    check(data.fingerprint(Path(__file__)) == code and model.sources() == provenance["inference"]["sources"],
          "Scoring drift")
    return data.save(out, encode(dict(metrics, study=provenance, score_sha256=code)))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    for k in ("train", "panel", "lock", "answers", "code"):
        p.add_argument("--"+k, required=True)
    print(run(**vars(p.parse_args())))
