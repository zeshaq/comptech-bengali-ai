#!/usr/bin/env python3
from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "finetune"))
from bn_integrity import eligible_rows
from bps_integrity import training_rows
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
import json, random
D = str(_DATA / "train"); OUT = D + "/ernie"
def rec(img, txt, kind): return {"image_info": [{"matched_text_index": 0, "image_url": img}], "text_info": [{"text": "OCR:", "tag": "mask"}, {"text": txt, "tag": "no_mask"}], "meta": {"kind": kind}}
def load(sub, kind):
    path = _DATA / "train" / sub / "manifest.jsonl"
    if kind == "bps":
        items = training_rows(path)
    elif kind == "faint":
        items = eligible_rows(path, faint=True)
    else:
        items = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    return [rec(f"{sub}/{r['img']}", r["ref"], kind) for r in items]
bn = [rec("bnhtrd/" + r["image_info"][0]["image_url"].split("images/", 1)[1], r["text_info"][1]["text"], "bnhtrd")
      for r in eligible_rows(_DATA / "finetune/sft_train.ernie.jsonl")]
bps, pr, fa, fm = load("bps_lines", "bps"), load("printed_lines", "printed"), load("bnhtrd_faint", "faint"), load("form_lines", "form")
rng = random.Random(31)
for x in (bn, bps, pr, fa, fm): rng.shuffle(x)
mixes = {"v2b": bn[:7000] + fa[:1500] + bps + pr + fm,              # base init, less BN-HTRd
         "v2c": bn[:2000] + fa[:500] + bps[:1000] + pr[:1500] + fm}  # v2 init, short top-up
import collections
for k, v in mixes.items():
    rng.shuffle(v)
    with open(f"{OUT}/sft_train_{k}.ernie.jsonl", "w", encoding="utf-8") as f:
        for r in v: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(k, len(v), collections.Counter(r["meta"]["kind"] for r in v))
