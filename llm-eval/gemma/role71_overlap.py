"""Post-score sensitivity only. Keep the full transfer panel as the sole primary comparison."""
import argparse
from collections import Counter
import os
from pathlib import Path
from random import Random

import role71_score as score
import role71_fit as fit

check = score.require
ANSWERS = "aab6838461f5095d141cf878563b0ca295176af7fae59690e39c1fdae40a7615"
INFERENCE = "1e5920d45c88c6676787b9deb7402e322f34b74d3ba4e938bd5e7a5c495dffd7"
SCORE = "2eafdd1119b33fc87a7d53785166245af9ff94f420e3c3b9ceabe768c80c5c1a"


def sensitivity(rows, shared):
    keys = sorted(set(rows["rules"])-shared)
    check(0 < len(keys) <= 96 and all(rows[k].keys() == rows["rules"].keys() for k in rows), "Broken groups")
    def summarize(core):
        return dict(groups=sum(core[k]["full"] for k in keys),pages=sum(core[k]["pages"] for k in keys),
                    support=sum(core[k]["supported"] for k in keys),
                    assertions=sum(sum(core[k]["false"]) for k in keys))
    left,right = rows["rules"], rows["ensemble"]
    delta = [int(right[k]["full"])-int(left[k]["full"]) for k in keys]
    rng = Random(7101)
    draws = sorted(sum(rng.choice(delta) for _ in keys) for _ in range(5000))
    return dict(kept=len(keys),excluded=len(shared),gain=delta.count(1),loss=delta.count(-1),
                pp=sum(delta)*100/len(keys),lower=draws[124]*100/len(keys),upper=draws[4874]*100/len(keys),
                per_reader={k:summarize(v) for k,v in rows.items()})


def audit(root):
    study = score.study
    summaries = study.read(root/"scores/role71.json")
    check(study.digest(summaries) == SCORE, "Run only after frozen scoring")
    original = study.strict(summaries)
    views, _ = study.sealed(root, INFERENCE, ANSWERS, replay=False)
    pages = score.test.verify(root/"role71-test",study.TEST)
    labels = set(fit.lexicon(root/"role71-fit")[0])
    training = Counter()
    exposed = set()
    for page, ref in pages:
        for _, key, _, _ in score.small.candidates("\n".join(page["lines"])):
            if key in labels:
                exposed.add(ref["group"])
                training[key] += 1
    check(len(training) == original["overlap"]["train"]["typed_forms"]
          and sum(training.values()) == original["overlap"]["train"]["typed_instances"], "Different exposure")
    core = {}
    for k in (*score.small.READERS,*study.MODELS):
        answers = (score.metric.choices(views[k])[0] if k in study.MODELS else
                   [r["answers"][k] for r in views["transfer"]])
        report, core[k] = score.metric.summarize(pages, answers)
        check(report["status"] == original["transfer"]["per_reader"][k]["status"],"Different scores")
    return dict(score=SCORE, script=study.digest(study.read(Path(__file__))),
                shared_forms=len(training), shared_instances=sum(training.values()),
                excluding_any_shared_form=sensitivity(core,exposed))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("root",type=Path)
    args = cli.parse_args()
    fit.data.private(args.root/"scores")
    print(score.study.save(args.root/"scores/role71-overlap.json",audit(args.root)))
