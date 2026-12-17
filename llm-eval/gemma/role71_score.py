"""Rebuild the sealed answers and return aggregate transfer, development and overlap counts only."""
import argparse
from collections import Counter
import os
from pathlib import Path

import role71_eval as test
import role71_metrics as metric
import role71_model as small
import role71_study as study
import role71_train_data as train
from receipt_run import digest, require

FIELDS = metric.FIELDS
SUPPORT = dict(unique=672, absent=192, conflict=144, duplicate=144)


def transfer(pages, views):
    rows = views["transfer"]
    require(len(rows) == len(pages) == 384 and small.syntax is test.binder and
            [p["id"] for p,_ in pages] == [r["id"] for r in rows], "Wrong case order")
    scores, core = {}, {}
    for name in (*small.READERS, *study.MODELS):
        if name in study.MODELS:
            decisions, validity = metric.choices(views[name])
        else:
            decisions = [r["answers"][name] for r in rows]
            validity = Counter(capped=0, malformed=0, invalid=0)
        report, table = metric.summarize(pages, decisions)
        require(len(table) == 96 and report["order"]["pairs"] == 576 and report["edits"]["pairs"] == 192
                and {k:v["n"] for k,v in report["by_reason"].items()} == SUPPORT
                and report["status"]["invalid"] == validity["invalid"], "Wrong decision totals")
        scores[name], core[name] = dict(report, validity=validity), table
    primary = metric.paired(core["rules"], core["ensemble"])
    return dict(per_reader=scores, ensemble_minus_rules=primary)


def development(pairs, choices):
    counters = {k: Counter() for k in small.READERS}
    support = Counter()
    for (row, annotations), reply in zip(pairs, choices, strict=True):
        require(row["id"] == reply["id"], "Missing development answer")
        states, truth = annotations["states"], row["targets"]
        support.update(states)
        for m, out in reply["answers"].items():
            count = counters[m]
            same = []
            for f, state, index in zip(FIELDS, states, truth, strict=True):
                require((state == "unique") == (index is not None), "Inconsistent development annotation")
                good = out[f] == index
                same.append(good)
                if good:
                    count[state+"_correct"] += 1
                elif index is None:
                    count["false_"+state] += 1
                else:
                    count["omission" if out[f] is None else "wrong_line"] += 1
            count.update(pages=1, complete=int(all(same)), fields=sum(same))
    return dict(support=support, per_reader=counters)


def vocabulary(pages, data, alphabet):
    keys = {}
    for split, pairs in {**data, "transfer":pages}.items():
        keys[split] = Counter(key for row,_ in pairs for _,key,_,_ in small.candidates("\n".join(row["lines"])))
    require(len(keys["train"]) == 2707 and len(keys["dev"]) == 987 and not keys["train"].keys()
            & keys["dev"].keys(), "Lexicon mismatch")
    output = dict(forms={s:len(k) for s,k in keys.items()})
    current = keys["transfer"]
    for split in ("train", "dev"):
        before = keys[split]
        labels = {s for _,s in before}
        normalized = {(k," ".join(s.split())) for k,s in before}
        output[split] = dict(typed_forms=len(before.keys() & current.keys()),
            typed_instances=sum(n for k,n in current.items() if k in before),
            untyped_forms=len(labels & {s for _,s in current}),
            collapsed_forms=len(normalized & {(k," ".join(s.split())) for k,s in current}))
    output["unseen_characters"] = len({c for _,s in current for c in s} - set(alphabet))
    output["affected_occurrences"] = sum(n for (_,s),n in current.items() if any(c not in alphabet for c in s))
    return output


def report(root, pin, receipt):
    views, times = study.sealed(root, pin, receipt)
    # Only after both evidence checks and the small-reader replay do we open the reference table.
    pages = test.verify(root/"role71-test", study.TEST)
    transfer_scores = transfer(pages, views)
    data = train.load(root/"role71-fit", study.strict(study.read(root/"text71/lock.json"))["fit"])
    dev = development(data["dev"], views["internal"])
    cfg = study.strict(study.read(root/"role71-models/config.json"))
    overlap = vocabulary(pages, data, cfg["alphabet"])
    code = {p.name:digest(study.read(p)) for p in map(Path, (__file__,metric.__file__))}
    return dict(lock=pin, answers=receipt, scorer=code, development=dev, overlap=overlap,
                transfer=transfer_scores, timing=times)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("root", type=Path)
    cli.add_argument("pin")
    cli.add_argument("receipt")
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    train.private(args.out.parent)
    require(args.out.resolve() == args.out.absolute() and not args.out.exists(), "New private output required")
    print(study.save(args.out, report(args.root, args.pin, args.receipt)))
