"""Add recognition examples without changing the boundary training set."""
import hashlib
import json
import random
import string
import unicodedata
from pathlib import Path

import numpy as np
import torch

from ink import HEIGHT, WIDTH, KEYS, Line, digest, load_image, manifest, require

N = 60_000
COLUMNS = ("word_images", "targets", "frames", "sizes")
WORD_DENY = "d951250caf4f56b9db047df182b1f0d165b53bcddfc7a170de71f81d02f03d73"
IMAGE_DENY = "5d1e14aa138aac9cd44d57ce8603e0a52eea1ef8ffeedc23c2a8f8f9ae5626be"


def core(word):
    return word.strip(string.punctuation + "৳।")


def select(texts, count=N):
    """A complete shuffled pass through existing Bangla word occurrences before any repeats."""
    candidates = [i for i, text in enumerate(texts) if any("অ" <= c <= "হ" for c in text)
                  and not any(c.isdecimal() for c in text)]
    require(candidates and count > 0, "Expected a Bengali training pool")
    chosen = []
    r = random.Random("word-replay-1217")
    while len(chosen) < count:
        r.shuffle(candidates)
        chosen.extend(candidates)
    return chosen[:count], len(candidates)


def replay(train):
    chosen, size = select(train["texts"])
    index = torch.tensor(chosen, device=train["frames"].device)
    record = hashlib.sha256(json.dumps(chosen, separators=(",", ":")).encode()).hexdigest()
    return ({k: train[k].index_select(0, index) for k in COLUMNS},
            dict(mode="replay", count=N, pool=size, order_sha256=record))


def added(root, expected, alphabet, denied, device):
    path = root / "summary.json"
    require(digest(path) == expected and not path.is_symlink(), "Wrong supplemental manifest digest")
    cfg = json.loads(path.read_bytes())
    require(cfg["version"] == "printed-syllables-1" and cfg["smoke"] is False
            and cfg["alphabet"].replace(" ", "") == alphabet and set(cfg["splits"]) == {"train"},
            "Expected the frozen training-only supplement")
    split = cfg["splits"]["train"]
    base = root / "train"
    require(split["images"] == split["words"] == split["unique_words"] == N
            and digest(base / "manifest.jsonl") == split["manifest_sha256"],
            "Training inventory mismatch")
    folder = base / "inputs"
    items = manifest(folder, split["inputs_sha256"])
    require(len(items) == N, "Incomplete supplement")
    lookup = {c: i + 1 for i, c in enumerate(alphabet)}
    x = np.zeros((N, HEIGHT, WIDTH), dtype=np.uint8)
    y = np.zeros((N, 24), dtype=np.int32)
    lengths, sizes = np.zeros(N, dtype=np.int64), np.zeros(N, dtype=np.int64)
    seen = set()
    with (base / "manifest.jsonl").open("rb") as f:
        for i, (info, raw) in enumerate(zip(items, f, strict=True)):
            row = json.loads(raw)
            text = row["label"]
            b = core(text)
            require({k: row[k] for k in KEYS} == info and row["blank"] is False
                    and len(row["words"]) == 1 and row["words"][0]["text"] == text
                    and 0 < len(text) <= 20 and unicodedata.normalize("NFC", text) == text
                    and b and b not in seen and b not in denied and text not in denied,
                    "Repeated, unexpected or conflicting label")
            seen.add(b)
            sample = Line.observe(load_image(folder, info))
            boxes = sample.regions(sample.targets(row["words"]))
            require(len(boxes) == 1, "Expected a single word")
            x[i], lengths[i] = sample.word(boxes[0])
            ids = [lookup[c] for c in text]
            sizes[i] = len(ids)
            y[i, :len(ids)] = ids
            require(int(np.ceil(lengths[i] / 1.12)) >= len(ids) + sum(a == b for a, b in zip(ids, ids[1:])),
                    "Insufficient frames under shrink augmentation")
    result = dict(zip(COLUMNS, (torch.from_numpy(v).to(device) for v in (x, y, lengths, sizes)), strict=True))
    return result, dict(mode="syllables", count=N, stage=expected, training=split["manifest_sha256"],
                        inputs=split["inputs_sha256"], renderer=cfg["scripts"])


def extend(train, dev, alphabet, mode, stage):
    if mode == "replay":
        require(not stage, "Unexpected supplemental inputs for replay")
        tensor, receipt = replay(train)
    elif mode == "syllables":
        require(stage and len(stage) == 2, "Bind both directory and digest")
        all_words = set(train["texts"]) | set(dev["texts"])
        denied = all_words | {core(w) for w in all_words}
        raw = "".join(h + "\n" for h in sorted(hashlib.sha256(w.encode()).hexdigest() for w in denied))
        require(hashlib.sha256(raw.encode()).hexdigest() == WORD_DENY, "Word exclusion history changed")
        tensor, receipt = added(Path(stage[0]), stage[1], alphabet, denied, train["frames"].device)
    else:
        raise ValueError("Unexpected supplement")
    # Training never reads plaintext after this point. Validation uses only the original dev set.
    train.pop("texts")
    for key in COLUMNS:
        require(train[key].shape[1:] == tensor[key].shape[1:] and train[key].dtype == tensor[key].dtype
                and len(tensor[key]) == N, "Mismatched tensor or training count")
        train[key] = torch.cat((train[key], tensor.pop(key)))
    receipt["total"] = len(train["frames"])
    require(receipt["total"] == 135776, "Expected the full schedule")
    return receipt
