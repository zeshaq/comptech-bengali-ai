#!/usr/bin/env python3
"""Assemble ERNIEKit SFT jsonl for v2 from prepared line sets under DATA_ROOT/train."""
from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[2]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
import json, random, os
D = str(_DATA / "train"); OUT = D + "/ernie"; os.makedirs(OUT, exist_ok=True)
rng = random.Random(9)
def rec(img, txt, kind):
    return {"image_info": [{"matched_text_index": 0, "image_url": img}], "text_info": [{"text": "OCR:", "tag": "mask"}, {"text": txt, "tag": "no_mask"}], "meta": {"kind": kind}}
tr = []
for l in open(str(_DATA / "finetune" / "sft_train.ernie.jsonl"), encoding="utf-8"):
    r = json.loads(l); tr.append(rec("bnhtrd/" + r["image_info"][0]["image_url"].split("images/", 1)[1], r["text_info"][1]["text"], "bnhtrd"))
for sub, kind in [("bps_lines", "bps"), ("printed_lines", "printed"), ("bnhtrd_faint", "faint")]:
    for l in open(f"{D}/{sub}/manifest.jsonl", encoding="utf-8"):
        r = json.loads(l); tr.append(rec(f"{sub}/{r['img']}", r["ref"], kind))
rng.shuffle(tr)
val = [json.loads(l) for l in open(str(_DATA / "finetune" / "sft_val.ernie.jsonl"), encoding="utf-8")]
val = [rec("bnhtrd/" + r["image_info"][0]["image_url"].split("images/", 1)[1], r["text_info"][1]["text"], "bnhtrd") for r in val]
for name, rs in [("sft_train_v2.ernie.jsonl", tr), ("sft_val_v2.ernie.jsonl", val)]:
    with open(f"{OUT}/{name}", "w", encoding="utf-8") as f:
        for r in rs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
import collections; print(len(tr), collections.Counter(r["meta"]["kind"] for r in tr), "val", len(val))
