"""Secondary analysis of equal-length digit changes in the frozen alphanumeric observations."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from unicodedata import decimal

if __package__:
    from . import alpha_study as study
else:
    import alpha_study as study

RESULT = "ef9abdfa4b7966952242e5272fac15ace7b69eb1409730d2df81cb0eb1faea8f"


def events(want, text):
    """Count fields, including cases where script and digit value change together."""
    if len(text) != len(want):
        return dict(different_length=True)
    flags = {"equal_length"}
    for a,b in zip(want,text,strict=True):
        if a == b or not a.isdecimal() or not b.isdecimal():
            continue
        if a.isascii() == b.isascii():
            flags.add("same_script_wrong_digit")
        else:
            flags.add("script_change")
            flags.add("same_value" if decimal(a) == decimal(b) else "wrong_value")
            flags.add("to_bengali" if a.isascii() else "to_ascii")
    return dict.fromkeys(flags,True)


def audit(lab):
    base = lab/"scores/alpha54.json"
    check, digest = study.check, study.runs.digest
    check(digest(base) == RESULT, "Wrong frozen result")
    info = json.loads(study.ev.read(base))
    stage = lab/"alpha54b-dev"
    check(digest(stage/"summary.json") == study.DATA and digest(stage/"manifest.jsonl") ==
          json.loads(study.ev.read(stage/"summary.json"))["manifest_sha256"], "Changed references")
    refs = [json.loads(row) for row in study.ev.read(stage/"manifest.jsonl").splitlines()]
    result = {}
    for arm in study.runs.ARMS:
        counters = defaultdict(Counter)
        for tag in study.tags(arm):
            path = lab/"alpha54/reads"/tag/"fields.jsonl"
            check(digest(path) == info["inventory"][tag]["panels"]["fields"]["predictions_sha256"],
                  "Changed observations")
            rows,_ = study.metrics.predictions(refs,path,None,True)
            for ref,words in zip(refs,rows,strict=True):
                check(len(words) == 1 and study.fields.old.located(ref["words"][0]["box"],words[0]["box"]),
                      "Unexpected unlocated field")
                if ref["kind"] != "code":
                    continue
                outcome = events(ref["label"], words[0]["text"])
                for key in ("all",ref["view"]):
                    counters[key].update(("n", *outcome))
        result[arm] = dict(counters)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("lab",type=Path)
    print(json.dumps(audit(cli.parse_args().lab),sort_keys=True))
