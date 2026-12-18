"""Freeze training words and gaps from the synthetic corpus. Block labels from prediction."""
import json
import unicodedata

import numpy as np
import torch

from ink import Line, KEYS, HEIGHT, WIDTH, digest, load_image, manifest, require

FULL = "3cfab00d70b28e72713e5d567065927788733ef632c1a337ad6225d7845a925a"
SMOKE = "7f56ec2db8ee2deb8f4b7fbb6728d70cfbe75b19408c58852707cbc23df6331d"


def summary(root, expected):
    path = root / "summary.json"
    require(expected in (FULL, SMOKE) and digest(path) == expected, "Unrecognized synthetic stage")
    data = json.loads(path.read_bytes())
    require(data["version"] == "printed-words-1" and data["smoke"] == (expected == SMOKE),
            "Wrong training corpus")
    alphabet = data["alphabet"].replace(" ", "")
    require(len(set(alphabet)) == len(alphabet) == 145, "Wrong character inventory")
    return data, alphabet


def arrays(root, split, config, alphabet):
    part = config["splits"][split]
    directory = root / split
    images = directory / "inputs"
    labels = directory / "manifest.jsonl"
    require(digest(labels) == part["manifest_sha256"], "Changed training labels")
    items = manifest(images, part["inputs_sha256"])
    require(len(items) == part["images"], "Line count mismatch")
    lookup = {c: i + 1 for i, c in enumerate(alphabet)}
    word_images = np.zeros((part["words"], HEIGHT, WIDTH), dtype=np.uint8)
    targets = np.zeros((part["words"], 24), dtype=np.int32)
    frames, sizes, texts, cuts, widths, labels_cut = [], [], [], [], [], []
    with labels.open("rb") as records:
        for row, raw in zip(items, records, strict=True):
            record = json.loads(raw)
            words = record["words"]
            require({k: record[k] for k in KEYS} == row and record["blank"] is (not words)
                    and record["label"] == " ".join(w["text"] for w in words),
                    "Unpaired synthetic data")
            sample = Line.observe(load_image(images, row))
            flags = sample.targets(words)
            for (mask, gap), flag in zip(sample.contexts(), flags, strict=True):
                cuts.append(mask)
                widths.append(gap)
                labels_cut.append(flag)
            for box, word in zip(sample.regions(flags), words, strict=True):
                i, text = len(texts), word["text"]
                require(text and len(text) <= 24 and text == unicodedata.normalize("NFC", text),
                        "Empty or malformed word")
                ids = [lookup[c] for c in text]
                targets[i, :len(ids)] = ids
                word_images[i], steps = sample.word(box)
                require(steps >= len(ids) + sum(a == b for a, b in zip(ids, ids[1:])),
                        "Insufficient CTC frames")
                frames.append(steps)
                sizes.append(len(ids))
                texts.append(text)
    require(len(texts) == part["words"] and 0 < sum(labels_cut) < len(labels_cut), "Incomplete split")
    return dict(word_images=word_images, targets=targets, frames=np.asarray(frames, np.int64),
                sizes=np.asarray(sizes, np.int64), texts=texts, cuts=np.stack(cuts),
                widths=np.asarray(widths, np.float32), labels_cut=np.asarray(labels_cut, np.float32))


def load(root, config, alphabet, device):
    output = {}
    stats = {}
    for split in ("train", "dev"):
        data = arrays(root, split, config, alphabet)
        stats[split] = dict(words=len(data["texts"]), gaps=len(data["cuts"]),
                            boundaries=int(data["labels_cut"].sum()), min_frames=int(data["frames"].min()),
                            max_frames=int(data["frames"].max()))
        output[split] = {k: torch.from_numpy(v).to(device) if k != "texts" else v for k, v in data.items()}
        del data
    require(set(output["train"]["texts"]).isdisjoint(output["dev"]["texts"]), "Repeated development word")
    return output["train"], output["dev"], stats
