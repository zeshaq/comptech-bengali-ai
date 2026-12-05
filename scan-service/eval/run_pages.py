"""Run held-out BN-HTRd pages through the scan service HTTP API and score page-level with gcer (hw_score normalisation).
Modes: lines (our segmentation), page (whole page one pass), oracle (dataset GT line crops, mode=crop, joined per page).
Env: OCR_URL, OCR_USER, OCR_PASS. Usage: run_pages.py MODE OUT.jsonl [limit]"""
from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[2]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
import sys, os, json, time, asyncio, httpx
sys.path.insert(0, str(_REPO / "eval")); sys.path.insert(0, str(_REPO / "eval"))
from hw_score import hn
from gcer import evaluate
URL = os.environ.get("OCR_URL", "http://127.0.0.1:8080")
AUTH = (os.environ["OCR_USER"], os.environ["OCR_PASS"]) if os.environ.get("OCR_USER") else None
BASE = os.path.dirname(os.path.abspath(__file__))
mode, out = sys.argv[1], sys.argv[2]
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 0
man = json.load(open(os.environ.get("MANIFEST", f"{BASE}/pages_manifest.json")))
PDIR = os.environ.get("PAGES_DIR", f"{BASE}/pages")
if limit: man = man[:limit]
done = {}
if os.path.exists(out):
    for l in open(out, encoding="utf-8"):
        r = json.loads(l); done[r["page"]] = r
sem = asyncio.Semaphore(4 if mode != "oracle" else 24)
async def call(c, path, data, fname, m):
    for a in range(4):
        try:
            async with sem:
                r = await c.post(f"{URL}/api/ocr", files={"file": (fname, data)}, data={"mode": m, "prep": os.environ.get("PREP", "v3"), "seg": os.environ.get("SEG", "v3")}, auth=AUTH)
            r.raise_for_status(); return r.json()
        except Exception as e:
            err = e; await asyncio.sleep(3 * (a + 1))
    raise err
async def one(c, m):
    t0 = time.time()
    if mode == "oracle":
        async def ln(l):
            if not l["crop"]: return ""
            return (await call(c, None, open(l["crop"], "rb").read(), os.path.basename(l["crop"]), "crop"))["text"]
        texts = await asyncio.gather(*[ln(l) for l in m["lines"]])
        hyp = "\n".join(t for t in texts); extra = {"n_lines_out": len(texts)}
    else:
        j = await call(c, None, open(f"{PDIR}/{m['img']}", "rb").read(), m["img"], mode)
        p = j["pages"][0]; hyp = j["text"]
        extra = {"n_lines_out": len(p["lines"]), "n_flagged": p["n_flagged"], "angle": p["angle"],
                 "lines": [{k: l[k] for k in ("i", "text", "conf", "flags", "poly")} for l in p["lines"]]}
    return {"page": m["page"], "mode": mode, "ref": m["ref"], "hyp": hyp, "n_lines_ref": m["n_lines"], "sec": round(time.time() - t0, 1), **extra}
async def main():
    async with httpx.AsyncClient(timeout=600, verify=False) as c:
        todo = [m for m in man if m["page"] not in done]
        with open(out, "a", encoding="utf-8") as f:
            for fut in asyncio.as_completed([one(c, m) for m in todo]):
                r = await fut; done[r["page"]] = r; f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
                print(r["page"], r["n_lines_ref"], r["n_lines_out"], r["sec"], flush=True)
    recs = list(done.values())
    s = evaluate([(hn(r["ref"]), hn(r["hyp"])) for r in recs])
    s["n_pages"] = len(recs); s["mode"] = mode
    s["line_count_exact_%"] = 100 * sum(r["n_lines_out"] == r["n_lines_ref"] for r in recs) / len(recs)
    json.dump(s, open(out.replace(".jsonl", ".score.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in s.items() if k != "top_missed_conjuncts"}, ensure_ascii=False))
asyncio.run(main())
