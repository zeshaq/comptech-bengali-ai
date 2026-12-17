"""Build matched digit panels from original training and two supplemental renderings on CPU."""
from collections import Counter
import hashlib
import json
import math
import random
import unicodedata

import numpy as np

from ink import HEIGHT, WIDTH, KEYS, Line, digest, load_image, manifest, require

COUNT = 24576
VERSION = "printed-numerals-1"
PRIOR = "228b7afe3c90f9a0ed53da419ca8422277949a8113c23dc499fa35bd87a53b2d"
SYLLABLES = "9c469a6d82cf938019f365e9f7ef7cce5ae8a3b2a300af9c642180b0455438c8"
ARMS = ("replay", "homogeneous", "mixed")
LATIN, BANGLA = "0123456789", "০১২৩৪৫৬৭৮৯"
MAP = str.maketrans(BANGLA, LATIN)
OPPOSITE = str.maketrans(BANGLA + LATIN, LATIN + BANGLA)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sequence_hash(strings):
    return sha("".join(s + "\n" for s in strings))


def value_key(text):
    return sha("".join(c for c in text.translate(MAP) if c in LATIN))


def check_pair(homogeneous, mixed, excluded):
    """Match every decimal value and separator, then prove complementary orientations per value."""
    require(len(homogeneous) == len(mixed) > 0, "Unequal number panels")
    first = {}
    counts = Counter()
    order = []
    for a, b in zip(homogeneous, mixed, strict=True):
        require(a.translate(MAP) == b.translate(MAP), "Mismatched number pair")
        for i, s in enumerate((a, b)):
            require(all(not c.isdecimal() or c in LATIN + BANGLA for c in s), "Unexpected script")
            scripts = {c in LATIN for c in s if c.isdecimal()}
            require(len(scripts) == i + 1, "Expected one script then two scripts")
        key = value_key(a)
        require(int(key[:2], 16) < 192 and key not in excluded, "Excluded value")
        order.append(key)
        counts[key] += 1
        if key in first:
            require(first[key] == (a.translate(OPPOSITE), b.translate(OPPOSITE)),
                    "Expected complementary orientations")
        else:
            first[key] = a, b
    require(set(counts.values()) == {2}, "Expected exactly two orientations per number")
    return sequence_hash(sorted(first)), sequence_hash(order)


def extract(root, arm, info, alphabet):
    """Recompute every crop using the same line and target code as the parent."""
    import torch
    from supplement import COLUMNS

    base = root / arm
    cfg = json.loads((base / "summary.json").read_bytes())
    require(cfg["arm"] == arm and cfg["alphabet"].replace(" ", "") == alphabet and
            all(cfg[k] == info[k] for k in ("version", "values", "values_sha256", "guards",
                                            "smoke", "order_sha256")), "Panel metadata mismatch")
    part = cfg["splits"]["train"]
    labels = base / "train/manifest.jsonl"
    images = base / "train/inputs"
    require(set(cfg["splits"]) == {"train"} and
            all(part[k] == COUNT for k in ("images", "words", "unique_labels", "unique_words")) and
            digest(labels) == part["manifest_sha256"] and info["arms"][arm] == dict(
                summary_sha256=digest(base / "summary.json"), manifest_sha256=part["manifest_sha256"],
                inputs_sha256=part["inputs_sha256"]), "Changed panel")
    items = manifest(images, part["inputs_sha256"])
    require(len(items) == COUNT, "Incomplete number corpus")
    lookup = {c: i + 1 for i, c in enumerate(alphabet)}
    x = np.empty((COUNT, HEIGHT, WIDTH), dtype=np.uint8)
    targets = np.zeros((COUNT, 24), np.int32)
    frames, sizes = np.empty(COUNT, np.int64), np.empty(COUNT, np.int64)
    texts, canvas = [], []
    with labels.open("rb") as stream:
        for i, (item, raw) in enumerate(zip(items, stream, strict=True)):
            row = json.loads(raw)
            text = row["label"]
            require({k: row[k] for k in KEYS} == item and row["blank"] is False and
                    len(row["words"]) == 1 and text == row["words"][0]["text"] and
                    0 < len(text) <= 24 and text == unicodedata.normalize("NFC", text),
                    "Invalid one-word record")
            line = Line.observe(load_image(images, item))
            box, = line.regions(line.targets(row["words"]))
            x[i], frames[i] = line.word(box)
            ids = [lookup[c] for c in text]
            targets[i, :len(ids)] = ids
            sizes[i] = len(ids)
            require(math.ceil(frames[i] / 1.12) >= len(ids) + sum(a == b for a, b in zip(ids, ids[1:])),
                    "Not enough frames for repeated symbols")
            texts.append(text)
            canvas.append((item["width"], item["height"]))
    tensors = {k: torch.from_numpy(v) for k, v in zip(COLUMNS, (x, targets, frames, sizes), strict=True)}
    return tensors, texts, canvas


def indices(texts, syllables, count=COUNT):
    """Choose fixed exposure without replacement from the three earlier pools."""
    rng = random.Random("printed-word-rehearsal-42")
    digits = [i for i, w in enumerate(texts) if any(c.isdecimal() for c in w)]
    lexical = [i for i, w in enumerate(texts) if not any(c.isdecimal() for c in w)]
    return dict(replay=rng.sample(digits, count), lexical=rng.sample(lexical, count),
                syllables=rng.sample(range(syllables), count))


def prepare(full, supplement_dir, numbers, pin):
    import torch
    import scratch_data
    import supplement

    require(digest(numbers / "summary.json") == pin, "Unexpected number corpus")
    cfg = json.loads((numbers / "summary.json").read_bytes())
    require(cfg["version"] == VERSION and cfg["smoke"] is False and cfg["values"] == COUNT // 2 and
            set(cfg["arms"]) == set(ARMS[1:]) and cfg["guards"] == dict(values=PRIOR,
                words=supplement.WORD_DENY, images=supplement.IMAGE_DENY), "Unexpected split or exclusion history")
    summary, alphabet = scratch_data.summary(full, scratch_data.FULL)
    train, dev, _ = scratch_data.load(full, summary, alphabet, "cpu")
    all_words = set(train["texts"]) | set(dev["texts"])
    forbidden = {value_key(w) for w in all_words if any(c.isdecimal() for c in w)}
    require(sequence_hash(sorted(forbidden)) == PRIOR, "Prior numeric value guard changed")
    added, _ = supplement.added(supplement_dir, SYLLABLES, alphabet,
                                all_words | {supplement.core(w) for w in all_words}, "cpu")
    pick = indices(train["texts"], supplement.N)
    result = {}
    for group, rows in pick.items():
        pool = added if group == "syllables" else train
        idx = torch.tensor(rows)
        for key in supplement.COLUMNS:
            result[f"{group}.{key}"] = pool[key].index_select(0, idx)
    del train, added
    for key in supplement.COLUMNS:
        result[f"dev.{key}"] = dev[key]
    words, sizes = [], []
    for arm in ARMS[1:]:
        array, text, canvas = extract(numbers, arm, cfg, alphabet)
        words.append(text)
        sizes.append(canvas)
        result.update({f"{arm}.{k}": v for k, v in array.items()})
    values, order = check_pair(*words, forbidden)
    require(values == cfg["values_sha256"] == digest(numbers / "values.sha256") and
            order == cfg["order_sha256"] and sizes[0] == sizes[1], "Order or canvas mismatch")
    metadata = dict(stage=pin, prior=PRIOR, parent_data=scratch_data.FULL, syllables=SYLLABLES,
                    alphabet=alphabet, values=values, order=order, count=COUNT, version=VERSION,
                    selection={k: sha(json.dumps(v, separators=(",", ":"))) for k, v in pick.items()})
    return result, metadata
