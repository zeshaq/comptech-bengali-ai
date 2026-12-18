"""Symmetric exclusion by decimal family using pinned digest inventories only."""
from pathlib import Path

if __package__:
    from . import alpha_fields as fields
else:
    import alpha_fields as fields

check, key = fields.CHECK, fields.key
TRAIN = "printed-alpha-2"
DEV = "alpha-fields-2"
LIMIT = 24
ADDITIONAL = {
    "alpha54-dev": {
        "values": "f0b7449ec34b7e3893e70c06dd6ea485c399c70595d42d1e12bfc43ffae7c9fb",
        "families": "f5aa10a4000c94dd4b1182f625015fc1770b55a546f2dbda193c159b60b3463e",
        "labels": "d6d088aff095f9e9d9d496036c2a177008351702c23a3a8ce199a9bdc17ea8ba",
        "images": "5579aa565786c89c0aee5008193b2a38c6ce07fad259c47c7e242d9d56869706",
    },
    "track52-train": {
        "values": "353e51027baae3a180346a16cd7724a5aa5474f9b39874a1ddbb3844ba940e64",
        "families": "0af340fa32dc64419578e13e32274b5766c182e617192075ebfdef88b33e26ee",
        "labels": "e15e0844646730d86d85edc68ad1092a5d585a72a596cb2a252356c4ff29e103",
        "images": "a830d9ed08daacab6fbea779338ff3bb377ce356ec876fd1201377ac9f2e22e0",
    },
}
PINS = dict(fields.tracking.PINS)
for name, extra in {**fields.EXTRA, **ADDITIONAL}.items():
    PINS.update({name+"/"+k+".sha256": h for k, h in extra.items()})
GUARDS = key(fields.encode(PINS))


def guard(lab, train_pin=None):
    """Development may only consume summary and sorted opaque hashes from current training."""
    pool = fields.guards(lab)
    extra = ADDITIONAL.copy()
    if train_pin is not None:
        root = lab/"alpha54b-train"
        fields.private(root)
        path = root/"summary.json"
        summary = fields.parse(fields.read(path))
        check(fields.ink.digest(path) == train_pin and summary["version"] == TRAIN
              and summary["count"] == 12288 and summary["exclusions_sha256"] == GUARDS,
              "Unverified training supplement")
        extra[root.name] = {k: summary["files"][k+".sha256"] for k in ("values", "families", "labels", "images")}
    for folder, pins in extra.items():
        for kind, h in pins.items():
            values, _ = fields.tracking.sy.exclusions([lab/folder/(kind+".sha256")], h)
            pool[kind].update(values)
    return pool


def admissible(label, pool):
    """Literal-only inventories can hide a leading-zero alias of a shorter new sequence."""
    if not fields.allowed(label, pool):
        return False
    raw = fields.numeric(label)
    if not raw:
        return True
    check(len(raw) <= LIMIT, "Unexpected decimal length")
    bare = raw.lstrip("0") or "0"
    for padding in range(LIMIT-len(bare)+1):
        s = "0"*padding + bare
        ascii_hash = key(s)
        if ascii_hash in pool["values"]:
            return False
        for h in (ascii_hash, key(s.translate(fields.BENGALI))):
            if h in pool["words"] or h in pool["labels"]:
                return False
    return True


def scripts(paths):
    deps = [__file__, fields.__file__, fields.tracking.__file__, fields.ink.__file__, fields.vocabulary.__file__,
            fields.tracking.sy.__file__, fields.tracking.cw.__file__, fields.tracking.spacing.__file__,
            fields.tracking.boundary.__file__, fields.tracking.render.__file__, *paths]
    return {Path(p).name: fields.ink.digest(Path(p)) for p in deps}
