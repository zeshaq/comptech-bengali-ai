"""Pin both tracking fits, prior readers and the two blind input inventories."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

from ink import digest, require

METHODS = ("original", "parent", "relative", "compact", "expanded")
SEEDS = (1217, 1218, 1219)
FITS = {"compact": "cf2b0812f9222026885af8c9eadca37060bb0099c65b0a32937a750ce9d450d3",
        "expanded": "ed25d527526522615f4705449e370003c5a6f81b73f5c4c0e03bb568b1cfc4ae"}
FILES = ("training.json", "config.json", "context.safetensors")
LOCK = "b730c7a0629f5ae465eb6f127e06169a93857160bab4411b267a9634a592f487"
GPU = "e63a04a49530fdf3c285d1d83a16455aebba9777da19fe198db9d474664ac42e"
INPUTS = dict(main="921935ac11f6e7e00b016202241e7cafa1479b6d1c0b9c4635423b7441a0d439",
              ambiguity="307d46d58bdf6347ccf80c84b34c41353bc7409fbac080335e4f8030519383d3")
SIZES = dict(main=2048, ambiguity=32)
CODE = {
    "train_tracking.py": "d8c5379fe997f898eea10372f74b6cf78fe427672d7376ef762304ed9ce9c397",
    "observe_spacing.py": "e944ef5a4e54a333e786282b6128fe55499301d44e90363d8c8452529f01f3a2",
    "relative_spacing.py": "a5a826b13e6d462689f5dd9cc692cde1f7a4031a69eb6994965988e49f34cb8e",
    "line_pipeline.py": "716370e802c85120740502ab0aae4dd205a538bc0f4945ea9bf04d949f84eb69",
    "read_fields.py": "e2eee4279e89cbc42db1ce6e595ba8cc4abc9a4cb6c4bbe1c7881f46b81ce686",
}


def record(root, files):
    require(not root.is_symlink() and all((root/k).is_file() and not (root/k).is_symlink() for k in files),
            "Missing or indirect evidence")
    return "".join(f"{digest(root/k)}  {k}\n" for k in files).encode("ascii")


def paired(before, after):
    def except_key(source, key):
        return {k:v for k,v in source.items() if k != key}
    require([s["config"]["arm"] for s in (before,after)] == list(FITS)
            and before["timestamp"] < after["timestamp"]
            and except_key(before["config"],"arm") == except_key(after["config"],"arm")
            and except_key(before["metrics"],"losses") == except_key(after["metrics"],"losses")
            and except_key(before["evidence"],"index") == except_key(after["evidence"],"index")
            and before["evidence"]["index"] != after["evidence"]["index"]
            and before["final"] != after["final"], "Mismatched fits")


def check_fits(folders):
    fits, pins = [], {}
    for arm, expected in FITS.items():
        p = Path(folders[arm])
        require(sha256(record(p, FILES)).hexdigest() == expected, "Changed fit")
        info = json.loads((p/FILES[0]).read_bytes())
        config, m = info["config"], info["metrics"]
        require(config == json.loads((p/FILES[1]).read_bytes()) and digest(p/FILES[1]) == info["config_sha256"]
                and digest(p/FILES[2]) == info["weights"] and sha256(info["gpu"].encode()).hexdigest() == GPU
                and config["script"] == CODE["train_tracking.py"] and config["batch"] == 256
                and config["seed"] == 1217 and config["trainable"] == 157249 and info["strict"]
                and m["steps"] == 3920 and len(m["losses"]) == 14 and m["tokens_per_epoch"] == 1246285
                and m["positives_per_epoch"] == 194560, "Unverified training")
        pins[arm] = dict(receipt=expected, state=info["final"], weights=info["weights"])
        fits.append(info)
    paired(*fits)
    return pins, fits[0]["config"]


def seal(folders, readers):
    heads, shared = check_fits(folders)
    require(not readers.is_symlink() and digest(readers) == LOCK, "Wrong reader lock")
    old = json.loads(readers.read_bytes())
    require(old["gpu_sha256"] == GPU, "Wrong reader device")
    models = {str(s):old["models"][f"numbers42-mixed-{s}"] for s in SEEDS}
    code = {**CODE, **shared["source"]}
    for filename in ("tracking_lock.py", "read_tracking.py"):
        code[filename] = digest(Path(__file__).with_name(filename))
    require(all(not Path(__file__).with_name(k).is_symlink() and digest(Path(__file__).with_name(k)) == v
                for k,v in code.items()), "Changed observation bundle")
    return dict(readers=LOCK, models=models, cuts=old["frozen_cuts"], narrow=shared["narrow"],
                frozen=shared["frozen"], sources=code, inputs=INPUTS, gpu=GPU, heads=heads,
                methods=list(METHODS), sizes=SIZES, batch=32, gap_batch=1024, word_batch=192, threshold=0)


def local(lab):
    paths = {a: lab/"results"/("track52-"+a) for a in FITS}
    for arm,path in paths.items():
        require(record(path, FILES) == (lab/f"track52-{arm}.hashes").read_bytes(), "Host transfer mismatch")
    return seal(paths, lab/"numbers42"/"models.lock")


def dump(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False)+"\n").encode()


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("lab", type=Path)
    args = parser.parse_args()
    out = args.lab/"track52.lock"
    data = dump(local(args.lab))
    with out.open("xb") as f:
        f.write(data)
    print(digest(out))
