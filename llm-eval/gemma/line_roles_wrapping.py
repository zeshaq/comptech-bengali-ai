"""Offline explanation of Markdown errors on a closed trial. Never used by a reader or output adapter."""
import argparse
import json
from pathlib import Path

import line_roles_study as trial
from receipt_run import digest, require

LOCK = "852edc62db17b7d5a752d6a798ce7ec110890fe34aece4a3f7e26b6f5f6c0e39"
OFFICIAL = "3888556e95f0c9a1f131c04e52297310d56fe16406706d2ad485b066b1cc0012"
OPEN, CLOSE = "```json\n", "\n```"


def diagnostic(row):
    text = row["text"]
    if (row["stopped"] and text.startswith(OPEN) and text.endswith(CLOSE) and
            text.count("```") == 2):
        body = text[len(OPEN):-len(CLOSE)]
        if trial.metrics.parse(body) is not None:
            return True, dict(row,text=body)
    return False,row


def check(lab):
    folder = lab/"text57b"
    raw = trial.read(lab/"scores/line57b.json")
    require(digest(raw) == OFFICIAL, "Unrecognized primary result")
    official = trial.strict(raw)
    verify = trial.evaluate(lab/"select57b",folder,LOCK)
    require(verify == official, "Primary replay differs")
    pages = trial.fixture.build()
    results,paired = {}, {}
    _, control = trial.metrics.summarize(pages)
    for mode in trial.prompts.CONDITIONS:
        observations = {}
        for model in trial.MODELS:
            path = folder/model/"answers.jsonl"
            outputs = trial.read(path)
            require(digest(outputs) == official["runtime"][model]["hashes"]["answers.jsonl"],
                    "Unverified responses")
            rows = [trial.strict(v) for (key,_),v in zip(
                trial.prompts.schedule(),outputs.splitlines(),strict=True) if key == mode]
            flags,inspected = zip(*(diagnostic(r) for r in rows),strict=True)
            summary,observations[model] = trial.metrics.summarize(pages,inspected)
            name = model+"/"+mode
            prior = official["scores"][name]
            require(prior["status"]["invalid"] == sum(flags)+summary["status"]["invalid"],
                    "Changed failure count")
            results[name] = dict(single_markdown_wrapper=sum(flags),summary=summary)
        for baseline,records in (("control",control),("base",observations["base"])):
            paired[mode+"_bangla_minus_"+baseline] = trial.metrics.paired(records,observations["bangla"])
    return dict(primary=OFFICIAL, post_hoc=results, paired=paired)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("lab",type=Path)
    print(json.dumps(check(p.parse_args().lab),allow_nan=False,sort_keys=True))
