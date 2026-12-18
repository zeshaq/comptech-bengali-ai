"""Check both fitted heads and the exact archived Varied control before any study 89 reading."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re

import spacing78_lock as old
from tracking_lock import FILES, SEEDS, digest, dump, record, require


METHODS = ("varied","unary","joint")
ARCHIVE = "daf9b4176d8561de201a18e8068b46fd298cd0999be8743d20c0703968c3431f"
CONTROL = "57e43800ad6f34f53f24ab56f34b704312fa8b1fabaf65bc555ad87f15ff395d"
PROTOCOL = "661a7100898720f621b59a7b12262682802777467d5a287b6470acb0eea6da5b"
INITIAL = "b7e585b08d1b1f235ec51a73a846e795f7639fe16a9dc5d39dc0d61f8930d1c4"
INPUT = "4c988aaaccfdf0105d1b242f8e38a6b4963958eb1d3581204f0945044080eee0"
COUNT, GAPS = 5376, 104010
CODE = ("train_partition89.py","partition89.py","partition89_decode.py",
        "read_partition89.py","partition89_lock.py","PARTITION89.md")
RULES = {"varied":"logit>=0", "unary":"f32(logit+residual)>=0",
         "joint":"max-exact-binary32-sum,fewest-cuts,lexicographic-cuts"}
OUTPUTS = ("summary.json","positions.jsonl",*(m+".jsonl" for m in METHODS))


def document(path, pin):
    require(path.is_file() and not path.is_symlink() and digest(path) == pin, "Changed receipt")
    raw = path.read_bytes()
    value = json.loads(raw)
    require(dump(value) == raw, "Noncanonical receipt")
    return value


def inputs(archive, previous):
    control = document(archive,ARCHIVE)
    anchor = document(previous,old.PREVIOUS)
    require(control["heads"]["varied"]["receipt"] == CONTROL
            and anchor["final"] == control["heads"]["varied"]["state"]
            and control["previous"] == old.PREVIOUS, "Wrong archived control")
    scripts = dict(control["sources"])
    for name in CODE:
        scripts[name] = digest(Path(__file__).with_name(name))
    require(scripts["PARTITION89.md"] == PROTOCOL and
            all(not Path(__file__).with_name(name).is_symlink() and
                digest(Path(__file__).with_name(name)) == pin for name,pin in scripts.items()),
            "Changed inherited code or protocol")
    return control,anchor,scripts


def config(anchor, sources, arm):
    require(arm in METHODS[1:], "Unknown trained head")
    before = anchor["config"]
    return dict(before, arm=arm, architecture="line-partition-89-v1",rank=16,trainable=159335,
                initial=INITIAL,base_initial=before["initial"],base_script=before["script"],
                previous=old.PREVIOUS,reduction="float64",script=sources["train_partition89.py"],
                extension=sources["partition89.py"],replay=sources["train_spacing78.py"],protocol=PROTOCOL)


def validate(arm, doc, control, anchor, sources):
    require(doc["initial_logits"] == control["probe"], "Changed initial logits")
    if arm == "varied":
        old.validate("varied",doc,anchor,sources)
        return
    require(doc.keys() == anchor.keys() | {"initial_logits"}
            and dump(doc["config"]) == dump(config(anchor,sources,arm))
            and dump(doc["evidence"]) == dump(anchor["evidence"]), "Different inputs or configuration")
    for k in ("gpu","gpu_name","torch","cuda","strict","tf32","cudnn_tf32"):
        require(dump(doc[k]) == dump(anchor[k]), "Wrong training environment")
    metrics = doc["metrics"]
    require(dump(dict(metrics,losses=anchor["metrics"]["losses"])) == dump(anchor["metrics"])
            and metrics["steps"] == 4144 and metrics["tokens_per_epoch"] == 1319625
            and metrics["positives_per_epoch"] == 206336 and len(metrics["losses"]) == 14
            and all(map(old.positive,metrics["losses"])), "Changed objective or exposure")
    require(re.fullmatch("[a-f0-9]{64}",doc["final"]) and doc["final"] != INITIAL
            and all(old.positive(doc[k]) for k in ("peak_allocated_mib","peak_reserved_mib",
                "encode_seconds","training_seconds","elapsed"))
            and doc["peak_allocated_mib"] <= doc["peak_reserved_mib"]
            and doc["encode_seconds"]+doc["training_seconds"] <= doc["elapsed"], "Inconsistent training receipt")


def seal(folders, archive, previous):
    require(set(folders) == set(METHODS), "Wrong comparison")
    control,anchor,sources = inputs(archive,previous)
    heads, end = {}, old.start(anchor)+anchor["elapsed"]
    for arm in METHODS:
        root = folders[arm]
        fingerprint = sha256(record(root,FILES)).hexdigest()
        require({p.name for p in root.iterdir()} == set(FILES)
                and (arm != "varied" or fingerprint == CONTROL), "Incorrect fit inventory")
        doc = document(root/FILES[0],digest(root/FILES[0]))
        require(dump(doc["config"]) == (root/FILES[1]).read_bytes()
                and digest(root/FILES[1]) == doc["config_sha256"] and digest(root/FILES[2]) == doc["weights"],
                "Unbound parameters")
        validate(arm,doc,control,anchor,sources)
        start = old.start(doc)
        require(start > end, "Wrong order or overlapping fits")
        end = start+doc["elapsed"]
        heads[arm] = dict(receipt=fingerprint,state=doc["final"],weights=doc["weights"])
    require(len({row["state"] for row in heads.values()}) == len(METHODS)
            and heads["varied"] == control["heads"]["varied"], "Unmatched control or duplicate weights")
    require(control.pop("threshold") == 0, "Unexpected archived decision rule")
    return dict(control, sources=sources, archive=ARCHIVE, inputs={"ordinary":INPUT},sizes={"ordinary":COUNT},
                methods=list(METHODS),heads=heads,gaps=GAPS,rules=RULES)


def local(lab):
    folders = {name:lab/("spacing78" if name == "varied" else "partition89")/"fit"/name for name in METHODS}
    for name,folder in folders.items():
        receipt = folder.with_name(name+".hashes")
        require(not receipt.is_symlink() and record(folder,FILES) == receipt.read_bytes(), "Host receipt changed")
    return seal(folders,lab/"spacing78/models.lock",lab/"results/spacing59-varied/training.json")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    root = cli.parse_args().lab
    require(root.resolve() == root.absolute() and not any((p/".git").exists() for p in (root,*root.parents))
            and not (root/"partition89").is_symlink(), "Use an owner-only lab outside Git")
    body = dump(local(root))
    out = root/"partition89/models.lock"
    with out.open("xb") as f:
        f.write(body)
    print(digest(out))
