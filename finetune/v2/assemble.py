#!/usr/bin/env python3
"""Assemble ERNIEKit SFT jsonl for v2 from prepared line sets under DATA_ROOT/train."""
from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "finetune"))
from bn_integrity import eligible_rows
from bps_integrity import training_rows
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
import json, random, os
D = str(_DATA / "train"); OUT = D + "/ernie"; os.makedirs(OUT, exist_ok=True)
rng = random.Random(9)
def rec(img, txt, kind):
    return {"image_info": [{"matched_text_index": 0, "image_url": img}], "text_info": [{"text": "OCR:", "tag": "mask"}, {"text": txt, "tag": "no_mask"}], "meta": {"kind": kind}}
tr = []
for r in eligible_rows(_DATA / "finetune/sft_train.ernie.jsonl"):
    tr.append(rec("bnhtrd/" + r["image_info"][0]["image_url"].split("images/", 1)[1], r["text_info"][1]["text"], "bnhtrd"))
for sub, kind in [("bps_lines", "bps"), ("printed_lines", "printed"), ("bnhtrd_faint", "faint")]:
    path = _DATA / "train" / sub / "manifest.jsonl"
    if kind == "bps":
        items = training_rows(path)
    elif kind == "faint":
        items = eligible_rows(path, faint=True)
    else:
        items = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    for r in items:
        tr.append(rec(f"{sub}/{r['img']}", r["ref"], kind))
rng.shuffle(tr)
val = eligible_rows(_DATA / "finetune/sft_val.ernie.jsonl")
val = [rec("bnhtrd/" + r["image_info"][0]["image_url"].split("images/", 1)[1], r["text_info"][1]["text"], "bnhtrd") for r in val]
for name, rs in [("sft_train_v2.ernie.jsonl", tr), ("sft_val_v2.ernie.jsonl", val)]:
    with open(f"{OUT}/{name}", "w", encoding="utf-8") as f:
        for r in rs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
import collections; print(len(tr), collections.Counter(r["meta"]["kind"] for r in tr), "val", len(val))
