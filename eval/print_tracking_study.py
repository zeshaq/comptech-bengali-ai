"""Bind paired blind predictions to matched training receipts and audit numeric aliases."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

if __package__:
    from . import print_tracking_metrics as metrics
else:
    import print_tracking_metrics as metrics
from print_tracking_keys import PINS, sy, check
from ink import digest
import tracking_lock as lock

SEAL = "398b011d3f949c2bb52c8bd5584c3de0ff4f00e92c5f890e5fb991f02db177d5"
EXCLUDE = "71600a82abad82379454fd675da5100470fd42ee3789403a5d5db56d53265e16"
HOST = {
    1217: "a3578a8a7cb87b52e665664eb513d9974a0de1ba2faecc51e5110adacc250727",
    1218: "bb3b4302570a6883a66555bc46dfdbea906fc3bd8e1ee9da8f355cd068bd8c0a",
    1219: "a5a1094b33c570a6ac03bcea190d7208492dbe8d36b774ea7a6adcd0b664c3be",
}


def alias(pair, blocked, band):
    collision = False
    a, b = pair
    for raw in (a, b, a+b):
        text = "".join(str(int(c)) for c in raw)
        bare = text.lstrip("0") or "0"
        direct = {sha256(s.encode("ascii")).hexdigest() for s in (text, bare)}
        check(not (direct & blocked) and all(int(v[:2], 16) in band for v in direct), "Direct collision")
        other = {sha256(bare.zfill(n).encode("ascii")).hexdigest() for n in range(len(bare)+1, 25)}
        if other & blocked:
            check(raw != a+b, "Unexpected complete code alias")
            collision = True
    return collision


def exclusions(lab):
    blocked = set()
    for k, pin in PINS.items():
        if k.endswith("values.sha256"):
            blocked.update(sy.exclusions([lab/k], pin)[0])
    root = lab/"track52-train"
    meta = root/"train/hashes.json"
    check(digest(meta) == "5002dcd29cb1df1532eb8512b36ea588ba680068f9df0cd00269bdd429631cf4"
          and digest(root/"plan.jsonl") == json.loads(meta.read_bytes())["local"]["plan.jsonl"], "Changed training")
    with (root/"plan.jsonl").open("rb") as stream:
        train = [alias(json.loads(row)["source"]["pair"], blocked, range(64)) for row in stream]
    check(len(train) == 2048 and sum(train) == 122, "Training alias audit mismatch")
    plan = lab/"track52-dev/sources.jsonl"
    check(digest(plan) == metrics.panel.DEV, "Changed source plan")
    sources = list(map(json.loads, plan.read_bytes().splitlines()))
    hits = {s["group"] for s in sources if alias(s["pair"], blocked, range(128, 160))}
    check(hits == sy.exclusions([lab/"track52-dev-aliases.sha256"], EXCLUDE)[0]
          and len(hits) == 13 and sum(s["ambiguous"] and s["group"] in hits for s in sources) == 2,
          "Changed padded-value sensitivity")
    return hits


def verify(lab):
    seal = lock.local(lab)
    path = lab/"track52.lock"
    check(digest(path) == SEAL and path.read_bytes() == lock.dump(seal), "Wrong run lock")
    keys = ["summary.json"] + [f"{k}/{a}.jsonl" for k in lock.INPUTS for a in lock.METHODS]
    paths, pins = [{k: {a: {} for a in lock.METHODS} for k in lock.INPUTS} for _ in range(2)]
    runs, geometry = {}, {}
    for seed, host in HOST.items():
        root = lab/"track52"/"reads"/str(seed)
        proof = root.with_suffix(".hashes")
        check(digest(proof) == host and proof.read_bytes() == lock.record(root, keys), "Wrong host receipt")
        info = json.loads((root/"summary.json").read_bytes())
        check(info["seed"] == seed and info["lock"] == SEAL and info["tag"] == f"numbers42-mixed-{seed}"
              and info["script"] == seal["sources"]["read_tracking.py"] and info["gpu"] == lock.GPU
              and info["torch"] == "2.8.0+cu128" and info["cuda"] == "12.8"
              and not info["benchmark"] and not info["tf32"] and info["conv_tf32"]
              and info["panels"].keys() == lock.INPUTS.keys(), "Runtime changed")
        for k, n in lock.SIZES.items():
            meta = info["panels"][k]
            times = meta["batch_seconds"]
            check(len(times) == n//32 and all(0 < s < math.inf for s in times)
                  and set(meta["receipts"]) == set(lock.METHODS), "Wrong batch counts")
            for a, v in meta["receipts"].items():
                p = root/k/(a+".jsonl")
                rows = p.read_bytes().splitlines()
                check(len(rows) == v["n"] == n and v["sha256"] == digest(p)
                      and sum(len(json.loads(r)["words"]) for r in rows) == v["regions"]
                      and geometry.setdefault((k, a), v["geometry"]) == v["geometry"], "Output drift")
                paths[k][a][seed], pins[k][a][seed] = p, v["sha256"]
        runs[seed] = info
    return paths, pins, runs


def score(lab):
    paths, pins, runs = verify(lab)
    hits = exclusions(lab)
    report = metrics.score(lab/"track52-dev", metrics.PACK, paths["main"], paths["ambiguity"],
                           pins=pins, sensitivity=hits)
    return dict(report, lock=SEAL, host=HOST, runs=runs, excluded=EXCLUDE,
                scoring={f.name: digest(f) for f in (Path(__file__), Path(metrics.__file__))})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    args = cli.parse_args()
    print(json.dumps(score(args.lab), sort_keys=True, allow_nan=False))
