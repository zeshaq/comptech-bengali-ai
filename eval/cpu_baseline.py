#!/usr/bin/env python3
"""CPU baselines: Tesseract ben, Tesseract ben (tessdata_best), EasyOCR bn.

Usage:
  python3 cpu_baseline.py [--testset DIR] [--out DIR] [--engines tesseract_fast,tesseract_best,easyocr]
  python3 cpu_baseline.py --kind line   # lines only (default: line+page)

Writes out/<engine>.jsonl, out/<engine>.score.json, out/summary.json
"""
from __future__ import annotations
from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[1]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
import argparse, json, os, sys, subprocess, tempfile, time
from pathlib import Path
from collections import defaultdict
sys.path.insert(0, str(Path(__file__).parent))
from gcer import evaluate

ROOT = Path(__file__).parent
TESSDATA_FAST = Path("/usr/share/tesseract-ocr/5/tessdata")
TESSDATA_BEST = Path(os.environ.get("TESSDATA_BEST", "/usr/share/tesseract-ocr/5/tessdata_best"))

def load_manifest(test_dir: Path, kind=None):
    recs = []
    for line in open(test_dir / "manifest.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if kind and r["kind"] != kind:
            continue
        recs.append(r)
    return recs

def tesseract(img: Path, tessdata: Path, psm: int) -> str:
    env = os.environ.copy()
    # tessdata_dir flag is more reliable than TESSDATA_PREFIX for mixed installs
    cmd = [
        "tesseract", str(img), "stdout",
        "-l", "ben",
        "--tessdata-dir", str(tessdata),
        "--psm", str(psm),
        "-c", "tessedit_create_txt=1",
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    # tesseract writes warnings to stderr; we still want stdout
    return (p.stdout or "").strip()

_easy_reader = None
def easyocr(img: Path) -> str:
    global _easy_reader
    if _easy_reader is None:
        import easyocr
        _easy_reader = easyocr.Reader(["bn"], gpu=False, verbose=False)
    # paragraph=True joins blocks; detail=0 returns strings
    parts = _easy_reader.readtext(str(img), detail=0, paragraph=True)
    if isinstance(parts, list):
        return "\n".join(str(x) for x in parts).strip()
    return str(parts).strip()

def score_and_write(engine, recs, hyps, out_dir: Path, extra_meta=None):
    pairs = []
    jsonl = out_dir / f"{engine}.jsonl"
    with open(jsonl, "w", encoding="utf-8") as f:
        for rec, hyp in zip(recs, hyps):
            rec2 = dict(rec)
            rec2["hyp"] = hyp
            rec2["engine"] = engine
            f.write(json.dumps(rec2, ensure_ascii=False) + "\n")
            pairs.append((rec["ref"], hyp))
    overall = evaluate(pairs)
    # sliced scores
    slices = {}
    for keyfn, name in (
        (lambda r: r["kind"], "kind"),
        (lambda r: r["condition"], "condition"),
        (lambda r: r["font"], "font"),
        (lambda r: r["bucket"] if r["kind"]=="line" else None, "bucket_lines"),
        (lambda r: f"{r['kind']}_{r['condition']}", "kind_condition"),
    ):
        groups = defaultdict(list)
        for rec, hyp in zip(recs, hyps):
            k = keyfn(rec)
            if k is None:
                continue
            groups[k].append((rec["ref"], hyp))
        slices[name] = {k: evaluate(v) for k, v in groups.items()}
    payload = {"engine": engine, "n": len(recs), "overall": overall, "slices": slices}
    if extra_meta:
        payload["meta"] = extra_meta
    (out_dir / f"{engine}.score.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", default=str(ROOT / "testset"))
    ap.add_argument("--out", default=str(ROOT.parent / "results" / "cpu-baselines"))
    ap.add_argument("--engines", default="tesseract_fast,tesseract_best,easyocr")
    ap.add_argument("--kind", default="all", choices=["all","line","page"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    test_dir = Path(args.testset)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    kind = None if args.kind == "all" else args.kind
    recs = load_manifest(test_dir, kind=kind)
    if args.limit:
        recs = recs[:args.limit]
    print(f"items={len(recs)} out={out_dir}")
    summary = {}
    for engine in args.engines.split(","):
        engine = engine.strip()
        hyps = []
        t0 = time.time()
        for i, rec in enumerate(recs, 1):
            img = test_dir / rec["img"]
            psm = 7 if rec["kind"] == "line" else 6
            if engine == "tesseract_fast":
                hyp = tesseract(img, TESSDATA_FAST, psm)
            elif engine == "tesseract_best":
                hyp = tesseract(img, TESSDATA_BEST, psm)
            elif engine == "easyocr":
                hyp = easyocr(img)
            else:
                raise SystemExit(f"unknown engine {engine}")
            hyps.append(hyp)
            if i % 100 == 0 or i == len(recs):
                print(f"  {engine} {i}/{len(recs)} elapsed={time.time()-t0:.1f}s", flush=True)
        meta = {"seconds": time.time() - t0}
        payload = score_and_write(engine, recs, hyps, out_dir, extra_meta=meta)
        o = payload["overall"]
        print(f"{engine}: CER={o['CER_%']:.2f} GER={o['GER_%']:.2f} WER={o['WER_%']:.2f} "
              f"conj_recall={o['conjunct_recall_all_%']:.2f} by_class={o['conjunct_recall_%']} n={payload['n']} s={meta['seconds']:.1f}")
        summary[engine] = payload
    (out_dir / "summary.json").write_text(json.dumps({
        k: {"n": v["n"], "seconds": v.get("meta",{}).get("seconds"), "overall": v["overall"],
            "kind_condition": {kk: {"CER_%": vv["CER_%"], "GER_%": vv["GER_%"], "conjunct_recall_all_%": vv["conjunct_recall_all_%"], "conjunct_recall_%": vv["conjunct_recall_%"]}
                               for kk, vv in v["slices"].get("kind_condition", {}).items()}}
        for k, v in summary.items()
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
