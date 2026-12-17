"""Verify final height-attention fits before opening an observation array."""
import argparse
from datetime import datetime, timedelta
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import struct

if __package__:
    from . import line_variation_seal as prior
else:
    import line_variation_seal as prior


check, digest, encode = prior.check, prior.digest, prior.encode
TAGS = ("uniform-1217","adaptive-1217","adaptive-1218","uniform-1218","uniform-1219","adaptive-1219")
ARCHIVE = "6a51fee5c53de60652891ca108d68a5d7f2ce1141f50c047fc285262a174216d"
NEW = {"fit_height85.py":"c68e59cd7992661955f5fecc2842e706fc82e2c5dce9d93ffcd5bfa2895d0792",
       "height85.py":"831f18bb9d9536ea6a4e19ec7ddbee3a11b43017d945ee133d03342d4e9b5529",
       "check_height85.py":"d24351fc17b6fe1dcae8d7bf8c45891fc0cd5bf512f4e53208e856e17c726ed3"}
SIZE, HEADER_SIZE = 27100244, 11952
HEADER = "8a167235fe8d9795026eb5506ee853b4e0bcc67fbd9fee8df570f2062c1d1a8d"
MATCH = ("init","plan","variations","device_rng")


def gate(path):
    """Verify the exact 131-entry layout and independently reconstruct the new tensor norm."""
    with prior.regular(path).open("rb") as f:
        check(os.fstat(f.fileno()).st_size == SIZE and int.from_bytes(f.read(8),"little") == HEADER_SIZE,
              "Unexpected checkpoint size")
        raw = f.read(HEADER_SIZE)
        check(sha256(raw).hexdigest() == HEADER, "Unexpected tensor layout")
        item = json.loads(raw)["vision.height.weight"]
        lo, hi = item["data_offsets"]
        check(item["shape"] == [8,128,1,1] and item["dtype"] == "F32" and hi-lo == 4096, "Wrong gate shape")
        f.seek(8+HEADER_SIZE+lo)
        values = struct.unpack("<1024f",f.read(hi-lo))
    check(all(map(math.isfinite,values)), "Nonfinite gate")
    return math.hypot(*values)


def validate(tag, config, report, scripts, weights, norm, control):
    """Authenticate changed fields explicitly and apply all unchanged #61 checks."""
    check(tag in TAGS, "Unscheduled fit")
    mode,s = tag.split("-")
    measured = report["gate_norm"]
    check(type(measured) is float and math.isfinite(measured) and measured >= 0
          and math.isclose(measured,norm,rel_tol=1e-12) and (norm > 0) == (mode=="adaptive")
          and report.keys() >= config.keys() and encode({k:report[k] for k in config}) == encode(config)
          and config["condition"] == mode and config["augmentation"] == "both"
          and type(config["params"]) is int and config["params"] == 6767749 and config["scripts"] == scripts
          and "gate_norm" not in config, "Mode or weight evidence mismatch")
    check(all(report[k] == control[k] for k in MATCH) and control["seed"] == int(s)
          and control["condition"] == "both", "Changed random schedule or initialization")
    # Check the full inherited recipe, epoch count, clocks, rates, GPU, plan and all metadata keys.
    def common(data):
        return dict({k:v for k,v in data.items() if k not in ("augmentation","gate_norm")},
                    params=6766725,condition="both")
    return prior.validate("both-"+s,common(config),common(report),scripts,weights)


def archive(lab):
    root = lab/"variation61"
    lock = prior.document(root/"models.lock",ARCHIVE)
    check(encode(lock) == encode(prior.lock(lab,prior.CODE/"emit_variation.py")),
          "Archived controls changed")
    controls = {}
    for s in prior.EXTRA:
        tag = "both-"+str(s)
        controls[s] = prior.document(root/tag/"training.json",lock["models"][tag]["training"])
    return controls, lock


def inspect_source(root, lock):
    scripts = dict(lock["scripts"], **NEW)
    check(not (root/"code").is_symlink() and {p.name for p in (root/"code").iterdir()} == {*scripts,"hashes"}
          and all(digest(root/"code"/k) == v == digest(prior.CODE/k) for k,v in scripts.items())
          and (root/"code/hashes").read_bytes() == "".join(
              f"{scripts[k]}  {k}\n" for k in sorted(scripts)).encode(), "Changed fitting code")
    return scripts


def preflight(root, scripts, control, check_pin):
    probe = prior.document(root/"probe.json", check_pin)
    check(probe.keys() == {"archive","model","source","checks"}
          and probe["archive"] == scripts["line_crnn.py"] and probe["model"] == scripts["height85.py"]
          and probe["source"] == scripts["check_height85.py"] and type(probe["checks"]) is list
          and len(probe["checks"]) == 2, "Missing device preflight")
    for b,r in zip((False,True),probe["checks"],strict=True):
        check(r.keys() == {"bf16","init","gradients","params"} and r["bf16"] is b
              and r["init"] == control["init"] and r["params"] == 6767749
              and r["gradients"].keys() == {"uniform","adaptive"} and r["gradients"]["uniform"] == 0.
              and prior.positive(r["gradients"]["adaptive"]), "Failed gradient or identity check")


def lock(lab, check_pin, observer):
    root = lab/"height85"
    check(root.resolve() == root.absolute() and not any((p/".git").exists() for p in (root,*root.parents))
          and prior.fingerprint(observer) and digest(prior.CODE/"emit_height85.py") == observer,
          "Use original observer and private paths")
    controls, old = archive(lab)
    scripts = inspect_source(root,old)
    preflight(root,scripts,controls[1217],check_pin)
    end = max(datetime.fromisoformat(c["start"])+timedelta(seconds=c["seconds"]) for c in controls.values())
    models = {}
    for tag in TAGS:
        folder = root/tag
        check(not folder.is_symlink() and {p.name for p in folder.iterdir()} == set(prior.FILES.values()),
              "Incomplete fit")
        pins = models[tag] = {k:digest(folder/f) for k,f in prior.FILES.items()}
        record = "".join(f"{pins[k]}  {f}\n" for k,f in prior.FILES.items()).encode()
        check(prior.regular(root/(tag+".hashes")).read_bytes() == record, "Host transfer changed")
        config = prior.document(folder/"config.json",pins["config"])
        report = prior.document(folder/"training.json",pins["training"])
        norm = gate(folder/"lines.safetensors")
        start,stop = validate(tag,config,report,scripts,pins["weights"],norm,controls[int(tag[-4:])])
        check(start > end, "Training overlap or wrong order")
        end = stop
    check(len({m["weights"] for m in models.values()}) == len(TAGS), "Repeated checkpoint")
    return dict(version=prior.VERSION, env=old["env"], inputs=prior.BLIND, loader=prior.LOADER,
                emitter=prior.EMITTER, observer=observer, inherited=prior.OBSERVER,
                schedule=list(TAGS), models=models, scripts=scripts, archived=ARCHIVE, probe=check_pin)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab",type=Path)
    cli.add_argument("--probe",required=True)
    cli.add_argument("--observer",required=True)
    args = cli.parse_args()
    raw = encode(lock(args.lab,args.probe,args.observer))
    with (args.lab/"height85/models.lock").open("xb") as out:
        out.write(raw)
    print(sha256(raw).hexdigest())
